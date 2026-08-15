from typing import Tuple

LABEL_COLORS = {
    "basketball court": (255, 140, 0),
    "court": (255, 140, 0),
    "outdoor court": (255, 140, 0),
    "sports court": (255, 140, 0),
    "playground court": (255, 140, 0),
    "basketball hoop": (255, 215, 0),
    "basketball rim": (255, 215, 0),
    "rim": (255, 215, 0),
    "backboard": (255, 215, 0),
    "basketball net": (255, 215, 0),
    "goalpost": (255, 215, 0),
    "bench": (160, 100, 60),
    "park bench": (160, 100, 60),
    "bleacher": (160, 100, 60),
    "bleachers": (160, 100, 60),
    "grandstand": (160, 100, 60),
    "seating": (160, 100, 60),
    "garbage can": (120, 120, 120),
    "trash can": (120, 120, 120),
    "trash bin": (120, 120, 120),
    "waste bin": (120, 120, 120),
    "litter bin": (120, 120, 120),
    "dumpster": (120, 120, 120),
    "tree": (34, 139, 34),
    "trees": (34, 139, 34),
    "palm tree": (34, 139, 34),
    "bush": (34, 139, 34),
    "shrub": (34, 139, 34),
    "grass": (34, 139, 34),
    "lawn": (34, 139, 34),
    "building": (110, 110, 140),
    "buildings": (110, 110, 140),
    "house": (110, 110, 140),
    "apartment": (110, 110, 140),
    "office building": (110, 110, 140),
    "tower": (110, 110, 140),
    "warehouse": (110, 110, 140),
    "road": (90, 90, 90),
    "street": (90, 90, 90),
    "lane": (90, 90, 90),
    "highway": (90, 90, 90),
    "intersection": (90, 90, 90),
    "crosswalk": (90, 90, 90),
    "sidewalk": (90, 90, 90),
    "curb": (90, 90, 90),
    "barbed wire": (160, 160, 160),
    "razor wire": (160, 160, 160),
    "fence": (160, 160, 160),
    "chain-link fence": (160, 160, 160),
    "wire fence": (160, 160, 160),
    "guardrail": (160, 160, 160),
    "overpass": (140, 140, 170),
    "flyover": (140, 140, 170),
    "viaduct": (140, 140, 170),
    "elevated road": (140, 140, 170),
    "ramp": (140, 140, 170),
    "bridge": (100, 120, 180),
    "pedestrian bridge": (100, 120, 180),
    "footbridge": (100, 120, 180),
    "overhead bridge": (100, 120, 180),
    "underpass": (100, 120, 180),
}


def get_label_color(
    label: str, default: Tuple[int, int, int] = (0, 255, 0)
) -> Tuple[int, int, int]:
    if not label:
        return default
    return LABEL_COLORS.get(label.strip().lower(), default)


def get_map_bounds_and_resolution(
    carla_map,
    base_resolution: float = 5.0,
    max_resolution: float = 10.0,
    margin: float = 50.0,
    z_min: float = 0.0,
    z_max: float = 150.0,
) -> Tuple[Tuple[float, float, float, float, float, float], float]:
    points = []
    try:
        topology = carla_map.get_topology()
        for wp_start, wp_end in topology:
            for wp in (wp_start, wp_end):
                loc = wp.transform.location
                points.append((loc.x, loc.y))
    except Exception:
        points = []
    try:
        for sp in carla_map.get_spawn_points():
            loc = sp.location
            points.append((loc.x, loc.y))
    except Exception:
        pass
    if not points:
        bounds = (-500.0, 500.0, -500.0, 500.0, z_min, z_max)
        return bounds, base_resolution
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min = min(xs) - margin
    x_max = max(xs) + margin
    y_min = min(ys) - margin
    y_max = max(ys) + margin
    x_span = x_max - x_min
    y_span = y_max - y_min
    max_span = max(x_span, y_span)

    resolution = base_resolution * 2.0 if max_span > 2000.0 else base_resolution
    resolution = min(resolution, max_resolution)
    bounds = (x_min, x_max, y_min, y_max, z_min, z_max)
    return bounds, resolution


def world_to_screen(
    world_pos: Tuple[float, float],
    uav_pos: Tuple[float, float],
    view_range: float,
    surface_size: Tuple[int, int],
) -> Tuple[int, int]:
    width, height = surface_size
    scale = width / (2.0 * view_range)
    dx = world_pos[0] - uav_pos[0]
    dy = world_pos[1] - uav_pos[1]
    screen_x = int((dx + view_range) * scale)
    screen_y = int((dy + view_range) * scale)
    return screen_x, screen_y


def world_to_screen_bounds(
    world_pos: Tuple[float, float],
    bounds: Tuple[float, float, float, float, float, float],
    surface_size: Tuple[int, int],
) -> Tuple[int, int]:
    width, height = surface_size
    x_min, x_max, y_min, y_max, _, _ = bounds
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    scale_x = (width - 1) / x_span
    scale_y = (height - 1) / y_span
    screen_x = int((world_pos[0] - x_min) * scale_x)
    screen_y = int((world_pos[1] - y_min) * scale_y)
    return screen_x, screen_y


def get_arrow_points(
    uav_pos: Tuple[float, float],
    uav_yaw: float,
    bounds: Tuple[float, float, float, float, float, float],
    surface_size: Tuple[int, int],
    arrow_length_m: float = 20.0,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    import math

    start = world_to_screen_bounds((uav_pos[0], uav_pos[1]), bounds, surface_size)
    yaw_rad = math.radians(uav_yaw)
    end_world = (
        uav_pos[0] + arrow_length_m * math.cos(yaw_rad),
        uav_pos[1] + arrow_length_m * math.sin(yaw_rad),
    )
    end = world_to_screen_bounds(end_world, bounds, surface_size)
    return start, end


def draw_grid(
    surface,
    bounds: Tuple[float, float, float, float, float, float],
    grid_step: float = 50.0,
    color: Tuple[int, int, int] = (40, 40, 40),
    text_color: Tuple[int, int, int] = (120, 120, 120),
):
    import pygame

    width, height = surface.get_size()
    x_min, x_max, y_min, y_max, _, _ = bounds
    font = pygame.font.Font(None, 18)
    x = x_min
    while x <= x_max:
        sx, _ = world_to_screen_bounds((x, y_min), bounds, (width, height))
        pygame.draw.line(surface, color, (sx, 0), (sx, height))
        label = font.render(f"{int(x)}", True, text_color)
        surface.blit(label, (sx + 2, height - 18))
        x += grid_step
    y = y_min
    while y <= y_max:
        _, sy = world_to_screen_bounds((x_min, y), bounds, (width, height))
        pygame.draw.line(surface, color, (0, sy), (width, sy))
        label = font.render(f"{int(y)}", True, text_color)
        surface.blit(label, (2, sy + 2))
        y += grid_step
