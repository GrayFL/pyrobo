"""Small-batch differential plant kernel, numerically matching the array plant.

Tiny servo and final-gate batches spend more time dispatching NumPy operations
than doing arithmetic. Keep the same force equations, implicit drag solve and
constraint diagnostics, using scalar arithmetic for those batches only.
"""
import math
import numpy as np


def clip(value, lo, hi):
    return min(hi, max(lo, value))


def drag_force(speed, drag):
    return drag.coulomb * math.tanh(speed / drag.epsilon) + drag.linear * speed + drag.quadratic * abs(speed) * speed


def implicit_speed(speed, effort, mass, drag, h):
    free = speed + h * effort / mass
    lo, hi = min(0., free), max(0., free)
    value, scale = (lo + hi) / 2, h / mass
    for _ in range(32):
        t = math.tanh(value / drag.epsilon)
        resistance = drag.coulomb*t + drag.linear*value + drag.quadratic*abs(value)*value
        residual = value + scale*resistance - free
        if abs(residual) < 1e-12:
            break
        if residual < 0: lo = value
        if residual > 0: hi = value
        derivative = drag.coulomb / drag.epsilon * (1-t*t) + drag.linear + 2*drag.quadratic*abs(value)
        trial = value - residual / (1 + scale*derivative)
        value = trial if lo <= trial <= hi else (lo+hi)/2
    return value


def substep(old, commands, h, mode, c, m, diagnostics):
    out = old.copy()
    forces, torques, rows = [], [], []
    ay = min(c.lateral_acceleration, c.friction*c.gravity)
    tire_budget = c.friction*c.mass*c.gravity
    yaw_decel = c.yaw_deceleration or c.yaw_acceleration
    for row, command in enumerate(commands):
        x, y, yaw, v, w, steer, rate, old_a, old_aa, _ = map(float, old[row])
        left, right = (clip(float(u), -m.max_wheel_speed, m.max_wheel_speed) for u in command)
        vr = clip((left+right)/2, -m.max_reverse_speed, m.max_speed)
        turn = clip((right-left)/m.track, -m.max_yaw_rate, m.max_yaw_rate)
        if mode in ('soft_stop', 'estop'): vr = turn = 0.
        wlimit = ay / max(abs(v), abs(vr), 1e-12)
        turn = clip(turn, -wlimit, wlimit)
        flags = {}
        if diagnostics and mode == 'track':
            raw_v = (float(command[0])+float(command[1]))/2
            raw_w = (float(command[1])-float(command[0]))/m.track
            flags['reference_limited'] = abs(raw_v-vr)>1e-9 or abs(raw_w-turn)>1e-9
        goal = (vr-v)/c.velocity_time_constant
        limit = c.brake_acceleration if v*goal<0 else c.drive_acceleration
        a = clip(clip(goal, -limit, limit), old_a-c.linear_jerk*h, old_a+c.linear_jerk*h)
        aa_goal = (turn-w)/c.yaw_time_constant
        limit = yaw_decel if w*aa_goal<0 else c.yaw_acceleration
        aa = clip(clip(aa_goal, -limit, limit), old_aa-c.yaw_jerk*h, old_aa+c.yaw_jerk*h)
        force_request = c.mass*a + drag_force(v+h*a, c.longitudinal_drag)
        torque_request = c.yaw_inertia*aa + drag_force(w+h*aa, c.yaw_drag)
        lo = -c.brake_force if v>c.stop_epsilon else -c.drive_force
        hi = c.brake_force if v<-c.stop_epsilon else c.drive_force
        force, torque = clip(force_request, lo, hi), clip(torque_request, -c.yaw_torque, c.yaw_torque)
        if mode == 'coast': force = torque = 0.
        elif mode == 'estop':
            force = -math.copysign(c.brake_force, v) if v else 0.
            torque = -math.copysign(c.yaw_torque, w) if w else 0.
        available = math.sqrt(max(0., tire_budget**2-(c.mass*v*w)**2))
        demand = abs(force)/2 + abs(torque)/m.track
        scale = min(1., min(c.wheel_force, available/2)/max(demand, 1e-12))
        force, torque = force*scale, torque*scale
        if diagnostics and mode in ('track', 'soft_stop'):
            flags['effort_limited'] = abs(force-force_request)>1e-8 or abs(torque-torque_request)>1e-8
        nv = (implicit_speed(v, force, c.mass, c.longitudinal_drag, h)
              if abs(force-force_request)>1e-10 else v+h*a)
        nw = (implicit_speed(w, torque, c.yaw_inertia, c.yaw_drag, h)
              if abs(torque-torque_request)>1e-10 else w+h*aa)
        if mode == 'estop':
            if v*nv<0: nv = 0.
            if w*nw<0: nw = 0.
        if c.enforce_acceleration_limits:
            bound = (c.brake_acceleration if v*(nv-v)<0 else c.drive_acceleration)*h
            nv = v+clip(nv-v, -bound, bound)
            bound = (yaw_decel if w*(nw-w)<0 else c.yaw_acceleration)*h
            nw = w+clip(nw-w, -bound, bound)
        if c.clamp_velocity_reference and mode == 'track':
            if (vr-v)*(vr-nv)<=0: nv = vr
            if (turn-w)*(turn-nw)<=0: nw = turn
        if c.clamp_velocity_reference:
            if v*nv<0 or (abs(v)<c.stop_epsilon and nv*vr<0): nv = 0.
            if w*nw<0 or (abs(w)<c.stop_epsilon and nw*turn<0): nw = 0.
            if vr==0 and v*nv<=0: nv = 0.
            if turn==0 and w*nw<=0: nw = 0.
        if (mode!='track' or vr==0) and abs(nv)<c.stop_epsilon and abs((nv-v)/h)<.02: nv = 0.
        if turn==0 and abs(nw)<c.stop_epsilon: nw = 0.
        before_v, before_w = nv, nw
        nv, nw = clip(nv, -m.max_reverse_speed, m.max_speed), clip(nw, -m.max_yaw_rate, m.max_yaw_rate)
        scale = min(1., m.max_wheel_speed/max(abs(nv)+m.track*abs(nw)/2, 1e-12))
        nv, nw = nv*scale, nw*scale
        na, naa = (nv-v)/h, (nw-w)/h
        if diagnostics:
            flags['speed_hard_projection'] = abs(nv-before_v)>1e-10 or abs(nw-before_w)>1e-10
            flags['lateral_envelope_exceeded'] = abs(nv*nw)>ay+1e-8
            flags['linear_jerk_relaxed'] = abs(na-old_a)>c.linear_jerk*h+1e-7
            flags['angular_jerk_relaxed'] = abs(naa-old_aa)>c.yaw_jerk*h+1e-7
            flags['tire_envelope_exceeded'] = 2*math.hypot(abs(force)/2+abs(torque)/m.track, c.mass*nv*nw/2)>tire_budget+1e-6
        turn_step = (w+nw)*h/2
        half_turn = turn_step/2
        distance = (v+nv)*h/2*(math.sin(half_turn)/half_turn if half_turn else 1.)
        out[row] = [x+distance*math.cos(yaw+half_turn), y+distance*math.sin(yaw+half_turn),
                    yaw+turn_step, nv, nw, steer, rate, na, naa, 0.]
        forces.append(force); torques.append(torque); rows.append(flags)
    flags = {key:np.array([row[key] for row in rows], dtype=bool) for key in rows[0]} if rows else {}
    return out, np.asarray(forces), np.asarray(torques), flags
