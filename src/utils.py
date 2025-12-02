import open3d as o3d

def ground_grid_xz(size=10, step=1):
    lines = []
    points = []
    for i in range(-size, size +1, step):
        # lines // to z
        points.append([i, 0, -size])
        points.append([i, 0, size])
        lines.append([len(points) -2, len(points) -1])
        # lines // to x
        points.append([-size, 0, i])
        points.append([size, 0, i])
        lines.append([len(points) -2, len(points) -1])
        
    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(points)
    grid.lines = o3d.utility.Vector2iVector(lines)
    grid.colors = o3d.utility.Vector3dVector([[0.5, 0.5, 1] for _ in lines])
    
    return grid

def ground_grid_xy(size=10, step=1):
    lines = []
    points = []
    for i in range(-size, size +1, step):
        # lines // to z
        points.append([i, -size, 0])
        points.append([i, size, 0])
        lines.append([len(points) -2, len(points) -1])
        # lines // to x
        points.append([-size, i, 0])
        points.append([size, i, 0])
        lines.append([len(points) -2, len(points) -1])
        
    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(points)
    grid.lines = o3d.utility.Vector2iVector(lines)
    grid.colors = o3d.utility.Vector3dVector([[0.5, 0.5, 1] for _ in lines])
    
    return grid
  
