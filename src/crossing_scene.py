"""Deterministic campus pedestrian crossing, controlled by the scenario harness."""

import math

import carla

from campus_route import locate


class PedestrianCrossing:
    def __init__(self, world, road_map, spec):
        self.center = locate(road_map, spec)
        angle = math.radians(spec['yaw_deg'])
        self.forward = (math.cos(angle), math.sin(angle))
        self.right = (-math.sin(angle), math.cos(angle))
        self.side = spec['side']
        self.shoulder = spec['lane_width_m'] / 2 + 0.65
        self.stage = 'waiting'
        self.start_frame = None
        self.done_frame = None
        self.pause_until = None
        self.resumed_walking = False
        self.brake_frames = 0
        self.minimum_speed = None
        self.entry_speed = None
        self.resume_speed = 0.0
        self.walker = None
        kinds = sorted(world.get_blueprint_library().filter('walker.pedestrian.*'), key=lambda item: item.id)
        original = self.center
        for along, side, height in ((0, self.side, 0.55), (0, -self.side, 0.55), (0, self.side, 1.25),
                                    (0, -self.side, 1.25), (3, self.side, 0.75), (-3, self.side, 0.75),
                                    (3, -self.side, 0.75), (-3, -self.side, 0.75)):
            center = carla.Location(x=original.x + along * self.forward[0], y=original.y + along * self.forward[1], z=original.z)
            spawn = carla.Location(x=center.x + self.right[0] * self.shoulder * side,
                                   y=center.y + self.right[1] * self.shoulder * side, z=center.z + height)
            self.walker = world.try_spawn_actor(kinds[3], carla.Transform(spawn, carla.Rotation(yaw=spec['yaw_deg'] - side * 90)))
            if self.walker is not None:
                self.center, self.side = center, side
                break
        if self.walker is None:
            raise RuntimeError('Crossing participant could not be spawned on either shoulder')
        self.direction = carla.Vector3D(x=-self.right[0] * self.side, y=-self.right[1] * self.side)
        self.walker.apply_control(carla.WalkerControl(direction=self.direction, speed=0.0))

    def relative(self, position):
        dx, dy = position.x - self.center.x, position.y - self.center.y
        return dx * self.forward[0] + dy * self.forward[1], dx * self.right[0] + dy * self.right[1]

    def update(self, snapshot, ego_position, speed):
        if self.stage == 'waiting':
            along, lateral = self.relative(ego_position)
            if -13.0 <= along <= -7 and abs(lateral) < 2.4 and speed > 1.0:
                self.stage = 'crossing'
                self.start_frame = snapshot.frame
                self.entry_speed = speed
                self.walker.apply_control(carla.WalkerControl(direction=self.direction, speed=0.78))
        if self.stage == 'crossing':
            state = snapshot.find(self.walker.id)
            lateral = self.relative(state.get_transform().location)[1] * self.side if state else self.shoulder
            if lateral < -self.shoulder:
                self.walker.apply_control(carla.WalkerControl(direction=self.direction, speed=0.0))
                self.stage = 'cleared'
                self.done_frame = snapshot.frame
            else:
                if lateral <= 0.2 and self.pause_until is None:
                    # Pause briefly near the center so the episode tests a visible occupied lane.
                    self.pause_until = snapshot.timestamp.elapsed_seconds + 0.9
                    self.walker.apply_control(carla.WalkerControl(direction=self.direction, speed=0.0))
                elif self.pause_until is not None and not self.resumed_walking and snapshot.timestamp.elapsed_seconds >= self.pause_until:
                    self.resumed_walking = True
                    self.walker.apply_control(carla.WalkerControl(direction=self.direction, speed=0.78))
                self.minimum_speed = speed if self.minimum_speed is None else min(self.minimum_speed, speed)
        elif self.stage == 'cleared':
            self.resume_speed = max(self.resume_speed, speed)
        return self.stage

    def record_action(self, brake):
        if self.stage == 'crossing' and brake >= 0.2:
            self.brake_frames += 1

    def result(self):
        did_yield = self.done_frame is not None and self.brake_frames >= 4 and self.minimum_speed is not None and (
            self.minimum_speed < 0.8 or self.entry_speed - self.minimum_speed >= 1.1)
        return {'type': 'pedestrian_crossing', 'yield_observed': did_yield, 'trigger_frame': self.start_frame,
                'clear_frame': self.done_frame, 'braking_frames': self.brake_frames, 'crossing_side': self.side,
                'approach_speed_mps': self.entry_speed, 'minimum_speed_mps': self.minimum_speed,
                'resume_max_speed_mps': self.resume_speed}
