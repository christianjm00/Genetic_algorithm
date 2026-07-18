import numpy as np
def dist_pro_lineal(lis):
    sum_t=sum(lis)
    por_l=lis/sum_t
    l_pro_ac=pro_in(por_l)
    return por_l,l_pro_ac

def dis_exp(lis):
    lis_alt=np.e**(np.abs(lis)/np.e)
    por=lis_alt/sum(lis_alt)
    l_pro_ac=pro_in(por)
    return por,l_pro_ac

def dis_log(lis):
    lis_alt=np.log(1+np.abs(lis))
    por=lis_alt/sum(lis_alt)
    l_pro_ac=pro_in(por)
    return por,l_pro_ac

def dist_ran(lis):
    pos = np.argsort(lis)
    incr=np.arange(len(lis))+1
    pro_lis=incr/sum(incr)
    pro_lis_pos = np.zeros_like(pro_lis)
    pro_lis_pos[pos] = pro_lis
    l_pro_ac=pro_in(pro_lis_pos)
    return pro_lis_pos,l_pro_ac

def pro_in(por_l):
    l_pro_ac=[]
    pro_ac=0
    for i in range(len(por_l)):
        l_pro_ac.append(pro_ac)
        pro_ac+=por_l[i]
    return np.array(l_pro_ac)

def trans_lis(lis,por_des):
    lis=np.array(lis)
    #lis[lis==0]=10**(-8)
    lis_abs=np.abs(lis)+por_des
    lis_inv=1/np.copy(lis_abs)
    return lis_abs,lis_inv

def arreglo(lis,opt):
    lis=np.array(lis)
    if opt=="max":
        pun_ca=max(lis)
        lis_mod=lis-pun_ca
    elif opt=="min":
        pun_ca=min(lis)
        lis_mod=lis-pun_ca
    elif opt=="0":
        pun_ca=min(np.abs(lis))
        lis_mod=np.abs(lis)-pun_ca
    return lis_mod


