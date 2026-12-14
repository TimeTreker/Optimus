"""Vehicle timing, telemetry and startup checks shared by driving and recording."""

import math
import time

import carla


WORLD_HZ = 20
DT = 1 / WORLD_HZ


def steering_geometry(physics):
    front = physics.wheels[:2]
    rear = physics.wheels[2:4]
    dx = sum(wheel.location.x for wheel in front) - sum(wheel.location.x for wheel in rear)
    dy = sum(wheel.location.y for wheel in front) - sum(wheel.location.y for wheel in rear)
    wheelbase = math.hypot(dx, dy) / 2.
    return wheelbase if 2. < wheelbase < 6. else None, max(wheel.max_steer_angle for wheel in front)


def control_fields(control):
    return {'throttle': control.throttle, 'steer': control.steer, 'brake': control.brake,
            'reverse': control.reverse, 'hand_brake': control.hand_brake}


class LocalOdometry:
    def __init__(self):
        self.x = self.y = self.yaw = 0.0
        self.last_time = self.last_speed = None

    def update(self, timestamp, speed, yaw_rate):
        if self.last_time is not None:
            dt = timestamp - self.last_time
            distance = (speed + self.last_speed) * 0.5 * dt
            mid_yaw = self.yaw + yaw_rate * dt * 0.5
            self.x += distance * math.cos(mid_yaw)
            self.y += distance * math.sin(mid_yaw)
            self.yaw += yaw_rate * dt
        self.last_time, self.last_speed = timestamp, speed
        return {'x_m': self.x, 'y_m': self.y, 'yaw_rad': self.yaw}


def road_surface_height(world, point, height_tolerance=2.):
    surface_labels = {carla.CityObjectLabel.Roads, carla.CityObjectLabel.RoadLines,
                      carla.CityObjectLabel.Ground, carla.CityObjectLabel.Terrain}
    hits = world.cast_ray(carla.Location(x=point.x, y=point.y, z=point.z + 4),
                          carla.Location(x=point.x, y=point.y, z=point.z - 4))
    heights = (hit.location.z for hit in hits if hit.label in surface_labels
               and abs(hit.location.z - point.z) < height_tolerance)
    return min(heights, key=lambda height: abs(height - point.z), default=None)


def road_surface_at(world, point, height_tolerance=2.):
    return road_surface_height(world, point, height_tolerance) is not None


def wait_for_road(world, point, alternate_points=(), *, timeout=60., streaming_hint=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        world.tick()
        if any(road_surface_at(world, candidate) for candidate in (point, *alternate_points)):
            return
        if streaming_hint is not None and time.monotonic() >= deadline - timeout + 7.:
            location = streaming_hint + carla.Location(z=17.)
            world.get_spectator().set_transform(carla.Transform(location,carla.Rotation(pitch=-80.)))
            streaming_hint = None
        time.sleep(0.15)
    hits = world.cast_ray(point+carla.Location(z=10.),point+carla.Location(z=-10.))
    levels = [(str(hit.label),round(hit.location.z-point.z,2)) for hit in hits]
    raise RuntimeError(f'Town15 road collision did not stream in at the van spawn; nearby surfaces {levels}')
