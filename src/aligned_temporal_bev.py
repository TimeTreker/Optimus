"""Optional navigation-side adapter. Never writes back to perception or odometry."""
import base64,json
from urllib.request import Request,urlopen
import numpy as np

def packet(observation,mission_id,frame,sim_time_s,gnss,compass_rad,step,gnss_accuracy_m=None):
    # The map here contains only sensor geometry and its age; never include any SD road layer.
    graph=dict(observation['navigation_topology'])
    field=np.asarray(graph.pop('surface'))
    if field.shape!=(5,64,64) or not np.isfinite(field).all():raise ValueError('unexpected evidence')
    grid=np.rint(field.astype('f4')*255).clip(0,255).astype('u1')
    graph['surface_u8']=base64.b64encode(grid.tobytes()).decode()
    return dict(mission_id=mission_id,frame=int(frame),sim_time_s=float(sim_time_s),
                latitude=float(gnss[0]),longitude=float(gnss[1]),compass_rad=float(compass_rad),
                step=list(map(float,step)),memory_topology=graph,gnss_accuracy_m=gnss_accuracy_m)

def locate(endpoint,data,timeout=.05):
    """Call from the navigation worker. A timeout cannot hold up the perception thread."""
    keys=('mission_id','frame','sim_time_s','latitude','longitude')
    fallback={k:data[k] for k in keys}
    try:
        req=Request(endpoint.rstrip('/')+'/locate',data=json.dumps(data,allow_nan=False).encode(),
                    headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=timeout) as r:
            response=json.load(r)
        fix=response['navigation_fix']
        if any(fix[k]!=fallback[k] for k in keys[:3]):raise ValueError('stale navigation response')
        if not (-90<=fix['latitude']<=90 and -180<=fix['longitude']<=180):raise ValueError('invalid fix')
        return response
    except (OSError,ValueError,KeyError,TypeError):
        return dict(navigation_fix=dict(fallback,position_source='gnss'),decision='fallback',trust=0.)
