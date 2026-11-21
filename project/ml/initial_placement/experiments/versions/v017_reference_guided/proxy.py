"""Input and Transformer-derived features for a training-only reference proxy."""

import numpy as np
from .kernels import LayoutQuality

FEATURES=['log_nn_wire','log_n','pin_weight_fraction','edge_density','b_weight_cv',
          'p_weight_cv','area_cv','largest_area_fraction','log_nn_bbox_area',
          'log_nn_aspect','nn_b_distance','nn_p_distance','pin_span_x','pin_span_y',
          'rigid_fraction','preplaced_fraction']


def features(rectangles,areas,flags,b2b,p2b,pins):
    q=LayoutQuality(areas,flags,b2b,p2b,pins)
    n=len(areas);scale=np.sqrt(areas.sum());centers=rectangles[:,:2]+rectangles[:,2:]/2
    bw=float(q.weights.sum());pw=float(q.pin_weights.sum());total=max(bw+pw,1e-12)
    b=float(np.sum(abs(centers[q.first]-centers[q.second]).sum(-1)*q.weights))
    p=float(np.sum(abs(centers[q.pin_modules]-q.pin_coordinates).sum(-1)*q.pin_weights))
    extent=np.maximum((rectangles[:,:2]+rectangles[:,2:]).max(0)-rectangles[:,:2].min(0),1e-8)
    valid=pins[~(pins==-1).all(-1)]
    span=np.ptp(valid,axis=0)/scale if len(valid)>1 else np.zeros(2)
    cv=lambda a:float(np.std(a)/max(np.mean(a),1e-12)) if len(a) else 0.
    return np.array([np.log(max((b+p)/total/scale,1e-8)),np.log(n),pw/total,
                     len(q.weights)/max(n*(n-1),1),cv(q.weights),cv(q.pin_weights),
                     cv(areas),float(areas.max()/areas.sum()),np.log(np.prod(extent)/areas.sum()),
                     np.log(extent[0]/extent[1]),b/max(bw*scale,1e-12),p/max(pw*scale,1e-12),
                     *span,float((flags[:,:2]>0).any(-1).mean()),float((flags[:,1]>0).mean())])


def wire_reference(rectangles,areas,flags,b2b,p2b,pins,calibration):
    q=LayoutQuality(areas,flags,b2b,p2b,pins)
    total=float(q.weights.sum()+q.pin_weights.sum());scale=np.sqrt(areas.sum())
    coefficient=calibration['wire_distance_coefficient']
    model=calibration.get('reference_proxy')
    if model:
        if model['features']!=FEATURES:raise ValueError('Reference proxy feature schema changed')
        z=(features(rectangles,areas,flags,b2b,p2b,pins)-np.array(model['mean']))/np.array(model['scale'])
        prediction=float(model['intercept']+np.dot(z,np.array(model['coefficients'])))
        if np.isfinite(prediction):coefficient=float(np.exp(np.clip(prediction,np.log(.05),np.log(1.))))
    return max(1e-6,coefficient*total*scale)


def references(rectangles, areas, flags, b2b, p2b, pins, calibration):
    wire = wire_reference(rectangles, areas, flags, b2b, p2b, pins, calibration)
    model = calibration['area_proxy']
    if model['features'] != FEATURES: raise ValueError('Area proxy feature schema changed')
    z = (features(rectangles, areas, flags, b2b, p2b, pins)-np.array(model['mean']))/np.array(model['scale'])
    value = float(model['intercept']+np.dot(z, np.array(model['coefficients'])))
    return wire, float(areas.sum()*np.exp(np.clip(value, 0., np.log(2.))))
