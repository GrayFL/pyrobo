"""Vectorized objective terms and hard intent masks; candidate rows stay aligned."""
import numpy as np

from ...core import MotionPolicy
from pyrobo.core.geometry import wrap_angle
from .path import polyline_distances


def navigation_scores(context, search, poses, config, space, observation):
    final = poses
    speed, turn = search[:, 0], search[:, 1]
    c = context
    if c.mode == 'aligning':
        heading = np.abs(wrap_angle(final[:, 2] - c.goal[2]))
        score = 4*heading + 3*np.linalg.norm(final[:, :2] - c.goal[:2], axis=1) + abs(speed) + .15*abs(turn)
    elif c.mode == 'turn_braking':
        score = 5*turn**2 + 3*abs(speed)
    elif c.mode == 'turning':
        error = c.signed_error
        if error*c.turn_direction < 0:
            error += c.turn_direction*2*np.pi
        heading = np.abs(final[:, 2] - c.state[2] - error)
        score = 4*heading + 3*abs(speed) + .1*((turn - c.desired[1])/space.bounds()[1][1])**2
    else:
        max_speed = space.bounds()[1][0]
        distance = np.linalg.norm(final[:, :2] - c.target, axis=1)
        progress = np.zeros(len(final))
        if config.progress_weight:
            horizon = max(max_speed, abs(observation.chassis.velocity.linear))*(config.prediction_time+.5) + config.lookahead
            path_distance, progress = polyline_distances(final[:, :2], c.remaining,
                return_progress=True, max_progress=horizon)
        else:
            path_distance = polyline_distances(final[:, :2], c.remaining)
        # A quadratic cosine penalty is almost flat near alignment. Beside a
        # wall it can prefer standing still over a necessary safe small turn.
        heading = (abs(wrap_angle(final[:, 2]-c.direction)) if config.progress_weight
                   else 1-np.cos(final[:, 2]-c.direction))
        if c.mode == 'maneuvering':
            # Low-speed route recovery can follow the target in either gear.
            heading = np.minimum(abs(wrap_angle(final[:, 2]-c.direction)),
                                 abs(wrap_angle(final[:, 2]-c.direction+np.pi)))
        # The lookahead point determines steering, not a place to stop every
        # prediction horizon. Reward verified progress along the path instead.
        score = (config.position_weight*distance-config.progress_weight*progress + config.path_weight*path_distance
                 + config.heading_weight*heading + config.speed_weight*((speed-c.desired[0])/max_speed)**2)
        if c.remaining_distance < config.lookahead:
            score += config.progress_weight*np.linalg.norm(final[:, :2] - c.goal[:2], axis=1)
        score += .15*np.maximum(-speed, 0.) / max(-space.bounds()[0][0], .01)
        if not space.can_spin and c.remaining_distance < config.lookahead:
            weight = 2*(1 - min(c.distance_to_goal/config.lookahead, 1))
            score += weight*(1 - np.cos(final[:, 2] - c.goal[2]))
            if c.distance_to_goal <= config.goal_tolerance:
                score += 2*np.linalg.norm(final[:, :2] - c.goal[:2], axis=1)
        if space.can_spin and abs(observation.chassis.velocity.angular) > 1e-3:
            reversal = np.maximum(-turn*np.sign(observation.chassis.velocity.angular), 0)
            score += config.yaw_reversal_weight*(reversal/max(config.angular_acceleration*observation.dt, .1))**2
    if config.towing_turn_weight:
        yaw = space.yaw_reference(search)
        scale = max(float(np.max(abs(yaw))), .1)
        tight = np.maximum(abs(yaw)-abs(speed)/config.preferred_turn_radius, 0.) / scale
        rear = np.maximum(abs(yaw)*config.rear_extent-config.preferred_rear_speed, 0.) / (scale*config.rear_extent)
        score += config.towing_turn_weight*(tight**2 + rear**2)
    return score, np.ones(len(search), dtype=bool)


def teleop_scores(context, search, poses, config, space):
    desired = context.desired
    scale = np.maximum(space.bounds()[1], .1)
    delta = (search - desired) / scale
    score = 4*delta[:, 0]**2 + .2*delta[:, 1]**2
    if context.previous is not None:
        score += .06*np.sum(((search-context.previous)/scale)**2, axis=1)
    valid = np.ones(len(search), dtype=bool)
    if context.request.policy == MotionPolicy.TELEOP_AVOID:
        yaw = context.state[2]
        offset = poses[:, :2] - context.state[:2]
        lateral = -np.sin(yaw)*offset[:, 0] + np.cos(yaw)*offset[:, 1]
        actual_heading = wrap_angle(poses[:, 2] - yaw)
        requested_yaw = space.yaw_reference(desired[None])[0]
        # Bound deviation from the user's commanded arc, not from a made-up goal.
        angle = requested_yaw * config.prediction_time
        lateral_ref = desired[0] * config.prediction_time * np.sinc(angle/(2*np.pi)) * np.sin(angle/2)
        valid &= abs(lateral-lateral_ref) <= context.request.max_lateral_deviation + 1e-9
        valid &= abs(wrap_angle(actual_heading-angle)) <= context.request.max_heading_deviation + 1e-9
        score += .08*(lateral-lateral_ref)**2
        if context.preferred_turn_sign:
            reversal = np.maximum(-(search[:, 1]-desired[1])*context.preferred_turn_sign, 0.)
            score += .15*(reversal/scale[1])**2
    return score, valid
