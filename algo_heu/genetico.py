import random as rd
import numpy as np
import algo_heu.parte_0 as p0
#import parte_1 as p2
def sele(fun_r,lis,can_d):
    lis_c=lis.copy()
    #print("lis_c:",lis_c)
    lis_sele=[]
    for i in range(can_d):
        lis_alt=fun_r(lis_c)
        lis_alt_mod=lis_alt[1]
        #print("lis_alt:",lis_alt_mod)
        n_al=rd.random()
        #print("n_al:",n_al)
        pos_sel=np.searchsorted(lis_alt_mod,n_al )-1
        #print("pos_sel:",pos_sel)
        lis_sele.append(pos_sel)
        lis_c[pos_sel]=0
        #print("lis_c",lis_c)

    return lis_sele

def repr(lis_sele,can_p,lis_ind):
    ls_por= np.random.rand(can_p)
    #print("ls_por:",ls_por)
    lis_por=ls_por/sum(ls_por)
    #print("lis_por:",lis_por)
    ma_pa=lis_ind[lis_sele]
    #print("ma_pa:",ma_pa)
    l_ind_i=len(lis_ind[0])
    if l_ind_i<can_p:
        re_lis_por=lis_por.reshape(lis_por.shape[0],-1)
        #print("re_lis_por:",re_lis_por)
        ne_ind=re_lis_por*ma_pa
        #print("ne_ind:",ne_ind)
        ne_ind=np.sum(ne_ind,axis=0)
        #print("ne_ind",ne_ind)
    else:
        lis_po_pa=np.arange(len(ma_pa))
        #print("lis_po_pa:",lis_po_pa)
        lis_pos= np.random.choice(lis_po_pa, size=l_ind_i, p=lis_por)
        #print("lis_pos:",lis_pos)
        lis_tam=np.arange(len(lis_pos))
        ne_ind=ma_pa[lis_pos,lis_tam]
        #print("ne_ind:",ne_ind)
    return ne_ind
def dead_nac(sel_ind,lis_ind,lis_new):
    lis_ind_c=lis_ind.copy()
    #print("sel_ind:",sel_ind)
    va_0=lis_ind_c[sel_ind]
    #print("va_0:",va_0)
    lis_ind_c[sel_ind]=lis_new
    #print("lis_ind_c:",lis_ind_c)
    return lis_ind_c
def mutacion(lis_ind,mut_0,mul_1,lis_lim,lis_tf):

    lis_ind_c=lis_ind.copy()
    l_n=np.arange(len(lis_ind_c))
    l_p=np.random.permutation(l_n)
    
    #print("l_p:",l_p)
    l_i_p=lis_ind_c[l_p]
    #print("l_i_p:",l_i_p)
    mut_0=int(mut_0*len(lis_ind_c))
    if mut_0==0:
        mut_0=1
    #print("mut:",mut_0)
    l_p_s=l_p[:mut_0]
    #print("l_p_s:",l_p_s)
    ind_s=l_i_p[:mut_0]
    #print("ind_s:",ind_s)
    dim_ind_s=ind_s.shape
    #print(dim_ind_s)
    mara = np.random.uniform(0, mul_1, dim_ind_s)
    #print("mara:",mara)
    matf = np.random.randint(0, 2, dim_ind_s)
    #print("matf:",matf)
    ma_lis_0=lis_lim[:,0]
    ma_lis_0=np.tile(ma_lis_0, (dim_ind_s[0], 1))
    #print("ma_lis_0:",ma_lis_0)
    ma_lis_1=lis_lim[:,1]
    ma_lis_1=np.tile(ma_lis_1, (dim_ind_s[0], 1))
    #print("ma_lis_1:",ma_lis_1)
    del_mod_t_0=ind_s-ma_lis_0
    #print("del_mos_t_0:",del_mod_t_0)
    del_mod_t_1=ma_lis_1-ind_s
    #print("del_mod_t_1:",del_mod_t_1)
    del_mod_t_2=ma_lis_1-ma_lis_0
    #print("del_mod_t_2:",del_mod_t_2)
    #print("lis_tf[:,0]",lis_tf[:,0])
    mat_mod_0 = np.zeros_like(del_mod_t_0)
    mat_mod_0[:, lis_tf[:,0]] = del_mod_t_0[:, lis_tf[:,0]]
    mat_mod_0[:, ~np.array(lis_tf[:,0])] = del_mod_t_2[:, ~np.array(lis_tf[:,0])]
    mat_mod_0=-mat_mod_0
    #print("mat_mod_0:",mat_mod_0)
    #print("lis_tf[:,1]",lis_tf[:,1])
    mat_mod_1 = np.zeros_like(del_mod_t_1)
    mat_mod_1[:, lis_tf[:,1]] = del_mod_t_1[:, lis_tf[:,1]]
    mat_mod_1[:, ~np.array(lis_tf[:,1])] = del_mod_t_2[:, ~np.array(lis_tf[:,1])]
    #print("mat_mod_1:",mat_mod_1)
    del_mod_t_t=mat_mod_0*matf+mat_mod_1*(1-matf)
    mod_fin_ma=del_mod_t_t*mara
    #print("del_mod_t_t:",del_mod_t_t)
    #print("mod_fin_ma",mod_fin_ma)
    ind_n=ind_s+mod_fin_ma
    #print("ind_n",ind_n)
    lis_ind_c[l_p_s]=ind_n
    #print("lis_ind_c",lis_ind_c)
    return lis_ind_c

"""
ind_d=5
mard = np.random.rand(20, 4)
print("mard:",mard)
v_p=np.random.uniform(low=1, high=4, size=4)
v_p=np.array([-1,1])*v_p.reshape(v_p.shape[0],-1)
print("v_p:",v_p)
lis_tf=[]
for j in range(4):
    lis_tf_i=[]
    for k in range(2):
        d_i=np.random.randint(0, 2)
        if d_i==0:
            lis_tf_i.append(False)
        else:
            lis_tf_i.append(True)
    lis_tf.append(np.array(lis_tf_i))
lis_tf=np.array(lis_tf)
print("lis_tf:",lis_tf)    

lis_ge=np.random.uniform(low=-10, high=10, size=10)
#print("lis_ge:",lis_ge)
lis_ge_max=p0.arreglo(lis_ge,"max")
lis_ge_t_max=p0.trans_lis(lis_ge_max,0.01)
#print("lis_ge_t_max",lis_ge_t_max[0])
#print("lis_ge_t_max",lis_ge_t_max[1])
#print(v_p)
#cre_da(20,v_p)
l_nw_s=[]
for i in range(3):
    padre=np.random.randint(2,6)
    #print("padre",padre)
    sel_0=sele(p0.dist_pro_lineal,lis_ge_t_max[1],padre)
    #print("sel_0:",sel_0)
    nw_s_i=repr(sel_0,padre,mard)
    l_nw_s.append(nw_s_i)

l_nw_s=np.array(l_nw_s)
#print("l_nw_s:",l_nw_s)
l_nw_s_0=p2.cre_da(2,v_p)
#print("l_nw_s_0:",l_nw_s_0)
l_nw_s_t=np.vstack((l_nw_s, l_nw_s_0))
#print("l_nw_s_t:",l_nw_s_t)
sel_1=sele(p0.dist_pro_lineal,lis_ge_t_max[0],ind_d)
#print("sel_1:",sel_1)
mutacion(mard,0.25,0.35,v_p,lis_tf)
#dead_nac(sel_1,mard,l_nw_s_t)
#sel_2=sele(p0.dist_pro_lineal,lis_ge_t_max[0],ind_d)

"""

