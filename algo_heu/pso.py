import numpy as np
import random as rd
def calc_n_v(w,c1,c2,v_act,me_ex_g,me_ex_i,lis_ind):
    w=w.reshape(w.shape[0],-1)
    c1=c1.reshape(w.shape[0],-1)
    c2=c2.reshape(w.shape[0],-1)
    r1=np.random.rand(len(v_act))
    r1=r1.reshape(r1.shape[0],-1)
    r2=np.random.rand(len(v_act))
    r2=r2.reshape(r2.shape[0],-1)
    v_act=v_act.reshape(v_act.shape[0],-1)
    v_0=w*v_act
    delt_g=me_ex_g-lis_ind
    v_1=c1*r1*delt_g
    delt_i=me_ex_i-lis_ind
    v_2=c2*r2*delt_i
    v_n=v_0+v_1+v_2
    return v_n

def evu_lim(ne_ind,lis_lim,lis_tf):
    ne_ind_c=ne_ind.copy()
    li_v_0=np.array(lis_lim[:,0])
    li_v_1=np.array(lis_lim[:,1])
    com_p_0 = ne_ind_c < li_v_0
    comp_ma_tf_0 = not np.any(com_p_0)
    if comp_ma_tf_0==False:
        ma_pos_t_0=(com_p_0 & lis_tf[:,0]).astype(float)
        ma_edi_0=ma_pos_t_0*li_v_0
      
    com_p_1 = ne_ind_c > li_v_1
    comp_ma_tf_1 = not np.any(com_p_1)
    if comp_ma_tf_1==False:
        ma_pos_t_1=(com_p_1 & lis_tf[:,1]).astype(float)
        ma_edi_1=ma_pos_t_1*li_v_1
    if comp_ma_tf_0 and comp_ma_tf_1:
        return ne_ind_c
    else:
        if comp_ma_tf_0==False and comp_ma_tf_1:
            ma_t=ma_edi_0
        elif comp_ma_tf_0 and comp_ma_tf_1==False:
            ma_t=ma_edi_1
        else:
            ma_t=ma_edi_0+ma_edi_1
        if ma_t.shape == (0, 0) or (not np.any(ma_t != 0)):
            return ne_ind_c
        else:
            ne_ind_c[ma_t != 0] = ma_t[ma_t != 0]
            return ne_ind_c




