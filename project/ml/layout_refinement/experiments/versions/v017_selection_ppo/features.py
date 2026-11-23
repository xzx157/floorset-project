"""Constraint relations, wall slack and decision context from allowed geometry."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ..v013_calibrated_quality.features import POST_FEATURES

RELATIONS=('group_pair_density','group_contact_fraction','group_gap_mean','group_gap_max',
 'group_components_per_member','group_disconnected_fraction','group_largest_component',
 'mib_aspect_std','mib_aspect_range','mib_shape_excess','boundary_gap_mean','boundary_gap_max',
 'boundary_gap_std','boundary_rigid_gap','boundary_preplaced_gap',
 'room_slack_x_mean','room_slack_x_max','room_slack_y_mean','room_slack_y_max',
 'room_tight_x_fraction','room_tight_y_fraction','wall_hops_x','wall_hops_y')
STATIC_FEATURES=POST_FEATURES+RELATIONS
CONTEXT_FEATURES=('log_best','log_baseline','best_baseline_log_ratio','remaining_slots_fraction',
 'planned_lp_fraction','remaining_pool_fraction','raw_min_best_log_ratio','raw_mean_best_log_ratio',
 'raw_log_cost_std','evaluated_fraction')
ACTOR_FEATURES=STATIC_FEATURES+CONTEXT_FEATURES
STATE_FEATURES=tuple('pool_mean_'+n for n in STATIC_FEATURES)+tuple('pool_max_'+n for n in STATIC_FEATURES)+CONTEXT_FEATURES


def candidate_features(env,nodes):
    out=[];p=env.problem;flags=p.constraints;n=p.block_count;scale=env.objective.scale
    for node,base in zip(nodes,env.observations(nodes)):
        a=node.raw;xy=a[:,:2];far=xy+a[:,2:];lo=xy.min(axis=0);hi=far.max(axis=0)
        gaps=[];contacts=[];components=[];disconnected=[];largest=[];pairs=0
        for group in np.unique(flags[:,3]):
            ids=np.flatnonzero(flags[:,3]==group)
            if group<=0 or len(ids)<2:continue
            left,right=np.triu_indices(len(ids),1)
            overlap=np.minimum(far[ids[left]],far[ids[right]])-np.maximum(xy[ids[left]],xy[ids[right]])
            touching=(overlap>=0).all(axis=1)&(overlap>0).any(axis=1)
            g=np.maximum(-overlap,0).sum(axis=1)/scale
            gaps.extend(g);contacts.extend(touching);pairs+=len(g)
            graph=csr_matrix((np.ones(int(touching.sum())),(left[touching],right[touching])),shape=(len(ids),len(ids)))
            count,labels=connected_components(graph,directed=False)
            components.append(count/len(ids));disconnected.append(count>1)
            largest.append(np.bincount(labels).max()/len(ids))
        mean=lambda x:float(np.mean(x)) if len(x) else 0.
        maximum=lambda x:float(np.max(x)) if len(x) else 0.
        stds=[];ranges=[];excess=[]
        for group in np.unique(flags[:,2]):
            ids=np.flatnonzero(flags[:,2]==group)
            if group<=0 or len(ids)<2:continue
            aspect=np.log(a[ids,2]/a[ids,3]);stds.append(aspect.std());ranges.append(np.ptp(aspect))
            excess.append((len(np.unique(np.round(a[ids,2:],4),axis=0))-1)/len(ids))
        distances=np.column_stack((xy[:,0]-lo[0],hi[0]-far[:,0],hi[1]-far[:,1],xy[:,1]-lo[1]))/scale
        required=(flags[:,4,None]&np.array([1,2,4,8]))!=0
        d=distances[required]
        rigid=required&flags[:,:2].any(axis=1)[:,None]
        placed=required&(flags[:,1]!=0)[:,None]
        state=env.state(node);rooms,_=state.decoder.decode(env.sizes,env.reference_xy)
        slack=np.maximum(rooms[:n,2:]-a[:,2:],0)/scale
        hops=[]
        for graph in state.decoder.axes:
            depth=np.zeros(graph.count)
            for wall,targets in graph.order:
                for dest,_ in targets:depth[dest]=max(depth[dest],depth[wall]+1)
            hops.append(depth.max()/max(1,n))
        relations=[pairs/max(1,n*n),mean(contacts),mean(gaps),maximum(gaps),mean(components),
            mean(disconnected),mean(largest),mean(stds),mean(ranges),mean(excess),mean(d),maximum(d),
            float(np.std(d)) if len(d) else 0.,mean(distances[rigid]),mean(distances[placed]),
            mean(slack[:,0]),maximum(slack[:,0]),mean(slack[:,1]),maximum(slack[:,1]),
            mean(slack[:,0]<1e-8),mean(slack[:,1]<1e-8),*hops]
        out.append(np.r_[base,relations])
    result=np.asarray(out)
    if result.shape!=(len(nodes),len(STATIC_FEATURES)) or not np.isfinite(result).all():raise ValueError('invalid selection observation')
    return result


def context(raw_costs,best,baseline,slots,lp,original_count):
    log=np.log(np.maximum(raw_costs,1e-12))
    return np.array([np.log(best),np.log(baseline),np.log(best/baseline),slots/5,lp/16,
        len(raw_costs)/24,log.min()-np.log(best),log.mean()-np.log(best),log.std(),1-len(raw_costs)/original_count])
