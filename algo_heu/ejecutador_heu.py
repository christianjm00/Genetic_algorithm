import numpy as np
import algo_heu.genetico as ge
import algo_heu.pso as pso
import algo_heu.parte_0 as p0
import copy
import time as tm
import random as rd
import pickle

class algoritmo():
    """
        algoritmo genetico == alg_gene \n
        algoritmo pso == alg_pso \n
        maximizar = max \n
        minimizar = min \n
        cero = 0 \n
        lis_alg = lista de algoritmo
        lis_lim = lista de limites
        lis_tf = lista True and false
        lis_g_d = lista True and false que activan las datas
        fun_opt = funcion de optimizacion
        name = "nombre de algoritmo"
        ma_ind = matriz de individuos
        ma_evu = matriz de evualados
        data_opt = indivio optimo
        resu_opt = resultado del individuo optimo
    """
    def __init__(self,lis_alg,lis_lim,lis_tf,lis_g_d,lis_ind,mezcla,nu_int,dis_int,ojt,resu,ti_opt,fun_opt,name):
        self.name=name
        self.form_ge_d={"alg_gene":None,"alg_pso":None}
        self.ti_opt=ti_opt
        self.fun_opt=fun_opt
        self.list_alg=lis_alg
        self.lis_lim=np.array(lis_lim)
        self.lis_ind=np.array(lis_ind)
        self.lis_tf=np.array(lis_tf)
        self.lis_g_d=lis_g_d
        self.mezcla=mezcla
        self.nu_int=nu_int
        self.dis_int=dis_int
        self.ojt=ojt
        self.resu=resu
        inf_0=self.eje_ini()
        self.ma_ind=inf_0[0]
        self.ma_evu=inf_0[1]
        self.data_opt=None
        self.resu_obt=None
        self.lis_inter={"alg_gene":None,"alg_pso":None}
        self.dict_alg={"alg_gene":self.algoritmo_genetico(self.list_alg["alg_gene"]["lis_num_rul"],self.lis_ind[0],self.list_alg["alg_gene"]["cand_rep"],self.list_alg["alg_gene"]["cand_dea"],self.list_alg["alg_gene"]["new_da"],self.list_alg["alg_gene"]["mut_0"],self.list_alg["alg_gene"]["mut_1"],self.list_alg["alg_gene"]["desf"]),"alg_pso":self.algoritmo_pso(self.lis_ind[1],self.list_alg["alg_pso"]["r_w"],self.list_alg["alg_pso"]["r_c1"],self.list_alg["alg_pso"]["r_c2"])}
        
    class algoritmo_genetico():
        def __init__(self,lis_num_rul,ind,cand_rep,cand_dea,new_da,mut_0,mut_1,desf):
            self.lis_num_rul=lis_num_rul
            self.pro_rul=np.array(self.lis_num_rul)/sum(self.lis_num_rul)
            self.dict_rul={"r_p_lin":p0.dist_pro_lineal,"r_p_exp":p0.dis_exp,"r_p_log":p0.dis_log,"r_p_ra":p0.dist_ran}
            self.dict_num_rul={"r_p_lin":self.pro_rul[0],"r_p_exp":self.pro_rul[1],"r_p_log":self.pro_rul[2],"r_p_ra":self.pro_rul[3]}
            self.name_rult=["r_p_lin","r_p_exp","r_p_log","r_p_ra"]
            self.ind=ind
            #[2,4]
            self.cand_rep=cand_rep
            #0.25
            self.cand_dea=round(cand_dea*self.ind)
            #0.1
            self.new_da=round(new_da*self.ind)
            #0.25
            self.mut_0=mut_0
            #0.25
            self.mut_1=mut_1
            self.desf=desf

        def cre_da(self,ca_ind,lis_lim):
            new_da=np.array([np.random.uniform(lis_lim_i[0], lis_lim_i[1], ca_ind) for lis_lim_i in lis_lim])
            new_da=new_da.T
            return new_da
        def run(self,ma_ind,ma_evu,ti_opt,fun_opt,lis_lim,lis_tf):
            da_run=copy.deepcopy(ma_evu["alg_gene"])
            da_ind=copy.deepcopy(ma_ind["alg_gene"])
            da_run_1=copy.deepcopy(ma_evu["alg_gene"])
            da_ind_1=copy.deepcopy(ma_ind["alg_gene"])
            claves = list(da_run.keys())
   
            for i in range(len(claves)):
                da_evu=da_run[claves[i]][ti_opt]
                da_in_e=da_ind[claves[i]]
                da_ev_t=p0.trans_lis(da_evu,self.desf)
                pos_ele = np.random.choice(len(self.pro_rul), p=self.pro_rul)
                lis_r=da_ev_t[0]
                lis_inv=da_ev_t[1]
                lis_dead=ge.sele(self.dict_rul[self.name_rult[pos_ele]],lis_r,self.cand_dea)
                lis_pa=np.random.randint(self.cand_rep[0], self.cand_rep[1] +1, self.cand_dea-self.new_da)
                for i_0 in range(len(lis_pa)):
                    lis_repro=ge.sele(self.dict_rul[self.name_rult[pos_ele]],lis_inv,lis_pa[i_0])
                    ne_ind=ge.repr(lis_repro,len(lis_repro),da_in_e)
                    ne_evu=fun_opt(ne_ind)
                    da_run[claves[i]]["inf_ob_r"][lis_dead[i_0]]=ne_evu
                    da_ind[claves[i]][lis_dead[i_0]]=ne_ind
                da_new_ind=self.cre_da(self.new_da,lis_lim)
                i_2=0
                for i_1 in range(self.cand_dea-self.new_da,self.cand_dea):
                    da_ne_evu=fun_opt(da_new_ind[i_2])

                    da_run[claves[i]]["inf_ob_r"][lis_dead[i_1]]=da_ne_evu
                    da_ind[claves[i]][lis_dead[i_1]]=da_new_ind[i_2]
                    i_2+=1
                da_run[claves[i]][ti_opt]=p0.arreglo(da_run[claves[i]]["inf_ob_r"],ti_opt)
                ne_ind_mu=ge.mutacion(da_ind[claves[i]],self.mut_0,self.mut_1,lis_lim,lis_tf)
                da_ind_1[claves[i]]=ne_ind_mu
                pos_difer_tf=np.any(da_ind[claves[i]] != ne_ind_mu, axis=1)
                pos_difer=np.arange(len(pos_difer_tf))
                pos_difer=pos_difer[pos_difer_tf==True]
                ne_ev_mu=np.apply_along_axis(fun_opt, axis=1, arr=ne_ind_mu[pos_difer])
                da_run_1[claves[i]]["inf_ob_r"][pos_difer]=ne_ev_mu
                da_run_1[claves[i]][ti_opt]=p0.arreglo(da_run_1[claves[i]]["inf_ob_r"],ti_opt)
            return da_ind,da_ind_1,da_run,da_run_1

    class algoritmo_pso():
        def __init__(self,ind,r_w,r_c1,r_c2):
            self.r_w=r_w
            self.r_c1=r_c1
            self.r_c2=r_c2
            self.w=np.random.uniform(self.r_w[0], self.r_w[1], ind)
            self.c1=np.random.uniform(self.r_c1[0], self.r_c1[1], ind)
            self.c2=np.random.uniform(self.r_c2[0], self.r_c2[1], ind)
            self.opt_lo=None
            self.opt_go=None
            self.ve_act=np.zeros(ind)
        def run(self,ma_ind,ma_evu,ti_opt,fun_opt,lis_lim,lis_tf,da_opt,da_lo):
            self.opt_go=da_opt
            self.opt_lo=da_lo
            da_run=copy.deepcopy(ma_evu["alg_pso"])
            da_ind=copy.deepcopy(ma_ind["alg_pso"])
            claves = list(da_run.keys())
            for i in range(len(claves)):
                da_in_e=copy.deepcopy(da_ind[claves[i]])       
                v_ac=pso.calc_n_v(self.w,self.c1,self.c2,self.ve_act,self.opt_go,self.opt_lo[claves[i]],da_in_e)
                self.ve_act=v_ac
                da_in_e+=v_ac
                da_in_e=pso.evu_lim(da_in_e,lis_lim,lis_tf)
                ne_evu=np.apply_along_axis(fun_opt, axis=1, arr=da_in_e)
                da_run[claves[i]]["inf_ob_r"]=ne_evu
                da_ind[claves[i]]=da_in_e
                da_run[claves[i]][ti_opt]=p0.arreglo(da_run[claves[i]]["inf_ob_r"],ti_opt)
            return da_ind,da_run
       
        
    def eje_alg(self,list_alg):
        for i in list_alg:
            lis_mej_ex=[]
            lis_med_o=[]
            ma_da_ind=[]
            ma_da_evu=[]
            lis_pos_opt=[]
            
            fun=self.dict_alg[i]
            va_0=self.ma_evu[i]
            claves = list(va_0.keys())
            for i_0 in range(len(claves)):
                va_1=self.ma_evu[i][claves[i_0]]["inf_ob_r"]
                va_2=self.ma_evu[i][claves[i_0]][self.ti_opt]
                da_ob_0=self.evual(va_2,va_1)
                lis_mej_ex.append(da_ob_0[1])
                lis_med_o.append(da_ob_0[2])
                lis_pos_opt.append(da_ob_0[0])
                ma_da_ind.append(self.ma_ind[i][claves[i_0]])
                ma_da_evu.append(self.ma_evu[i][claves[i_0]])
            lis_mej_ex_age=copy.deepcopy(lis_mej_ex)
            lis_med_o_age=copy.deepcopy(lis_med_o)
            ma_da_ind_age=copy.deepcopy(ma_da_ind)
            ma_da_evu_age=copy.deepcopy(ma_da_evu)
            lis_pos_opt_age=copy.deepcopy(lis_pos_opt)
            lis_mej_ex_aps=copy.deepcopy(lis_mej_ex)
            lis_med_o_aps=copy.deepcopy(lis_med_o)
            ma_da_ind_aps=copy.deepcopy(ma_da_ind)
            ma_da_evu_aps=copy.deepcopy(ma_da_evu)
            lis_pos_opt_aps=copy.deepcopy(lis_pos_opt)
            inf_pos_age=self.compara_da(lis_mej_ex_age,lis_med_o_age)
            inf_pos_aps=self.compara_da(lis_mej_ex_aps,lis_med_o_aps)
            if i=="alg_gene":
                
                da_inf=fun.run(self.ma_ind,self.ma_evu,self.ti_opt,self.fun_opt,self.lis_lim,self.lis_tf)
                for i_0 in range(len(claves)):    
                    da_ob_1=self.evual(da_inf[2][claves[i_0]][self.ti_opt],da_inf[2][claves[i_0]]["inf_ob_r"])
                    da_ob_2=self.evual(da_inf[3][claves[i_0]][self.ti_opt],da_inf[3][claves[i_0]]["inf_ob_r"])
                    lis_mej_ex_age.append(da_ob_1[1])
                    lis_med_o_age.append(da_ob_1[2])
                    lis_pos_opt_age.append(da_ob_1[0])
                    lis_mej_ex_age.append(da_ob_2[1])
                    lis_med_o_age.append(da_ob_2[2])
                    lis_pos_opt_age.append(da_ob_2[0])
                    ma_da_ind_age.append(da_inf[0][claves[i_0]])
                    ma_da_ind_age.append(da_inf[1][claves[i_0]])
                    ma_da_evu_age.append(da_inf[2][claves[i_0]])
                    ma_da_evu_age.append(da_inf[3][claves[i_0]])
                inf_pos_age=self.compara_da(lis_mej_ex_age,lis_med_o_age)
                self.inser_da(i,claves,ma_da_ind_age[inf_pos_age[1]],ma_da_ind_age[inf_pos_age[3]],
                              ma_da_evu_age[inf_pos_age[1]],ma_da_evu_age[inf_pos_age[3]])
                self.evu_opt(ma_da_ind_age[inf_pos_age[1]][lis_pos_opt_age[inf_pos_age[1]]],inf_pos_age[0])
            elif i=="alg_pso":
                
                da_opt_lo={}
                for i_0 in range(len(claves)):
                    da_opt_lo_i={claves[i_0]:ma_da_ind_aps[i_0][lis_pos_opt_aps[i_0]]}
                    da_opt_lo.update(da_opt_lo_i)
                inf_pos_aps=self.compara_da(lis_mej_ex_aps,lis_med_o_aps)
                self.evu_opt(ma_da_ind_aps[inf_pos_aps[1]][lis_pos_opt_aps[inf_pos_aps[1]]],inf_pos_aps[0])
                da_inf=fun.run(self.ma_ind,self.ma_evu,self.ti_opt,self.fun_opt,self.lis_lim,self.lis_tf,ma_da_ind_aps[inf_pos_aps[1]][lis_pos_opt_aps[inf_pos_aps[1]]],da_opt_lo)
                for i_0 in range(len(claves)):    
                    da_ob_1=self.evual(da_inf[1][claves[i_0]][self.ti_opt],da_inf[1][claves[i_0]]["inf_ob_r"])
                    lis_mej_ex_aps.append(da_ob_1[1])
                    lis_med_o_aps.append(da_ob_1[2])
                    lis_pos_opt_aps.append(da_ob_1[0])
                    ma_da_ind_aps.append(da_inf[0][claves[i_0]])
                    ma_da_evu_aps.append(da_inf[1][claves[i_0]])
                inf_pos_aps=self.compara_da(lis_mej_ex_aps,lis_med_o_aps)
                self.evu_opt(ma_da_ind_aps[inf_pos_aps[1]][lis_pos_opt_aps[inf_pos_aps[1]]],inf_pos_aps[0])
                self.inser_da(i,claves,ma_da_ind_age[inf_pos_age[1]],ma_da_ind_age[inf_pos_age[3]],
                              ma_da_evu_age[inf_pos_age[1]],ma_da_evu_age[inf_pos_age[3]])
        if self.mezcla:
            if np.all(np.array(self.lis_ind) == self.lis_ind[0]):
                lis_mej_ex_0=np.concatenate((np.array(lis_mej_ex_age), np.array(lis_mej_ex_aps)))
                lis_med_o_0=np.concatenate((np.array(lis_med_o_age), np.array(lis_med_o_aps)))
                ma_da_ind_0=np.concatenate((np.array(ma_da_ind_age), np.array(ma_da_ind_aps)))
                ma_da_evu_0=np.concatenate((np.array(ma_da_evu_age), np.array(ma_da_evu_aps)))

                inf_pos_0=self.compara_da(lis_mej_ex_0,lis_med_o_0)
                for i in self.list_alg:
                    self.inser_da(i,claves,ma_da_ind_0[inf_pos_0[1]],ma_da_ind_0[inf_pos_0[3]],
                              ma_da_evu_0[inf_pos_0[1]],ma_da_evu_0[inf_pos_0[3]])
            else:
                print("no es posible mezclar la data")
    def inser_da(self,i,claves,ma_ind_ex,ma_ind_me,ma_ev_ex,ma_ev_me):
        ma_ind_2=np.concatenate((ma_ind_ex, ma_ind_me))
        v_pos_r=np.random.permutation(ma_ind_2.shape[0])
        ma_ind_2=ma_ind_2[v_pos_r]
        ma_ind_2=ma_ind_2[:ma_ind_ex.shape[0]]
        ma_evu_2_inf_0=np.concatenate((ma_ev_ex["inf_ob_r"], ma_ev_me["inf_ob_r"]))
        ma_evu_2_inf_0=ma_evu_2_inf_0[v_pos_r]
        ma_evu_2_inf_0=ma_evu_2_inf_0[:ma_ev_ex["inf_ob_r"].shape[0]]
        ma_evu_2_inf_1=p0.arreglo(ma_evu_2_inf_0,self.ti_opt)
        data_evu={"inf_ob_r":ma_evu_2_inf_0,self.ti_opt:ma_evu_2_inf_1}
        ma_sus_ind=[ma_ind_ex,ma_ind_me,ma_ind_2]
        ma_sus_evu=[ma_ev_ex,ma_ev_me,data_evu]
        for i_0 in range(len(claves)):
            self.ma_ind[i][claves[i_0]]=ma_sus_ind[i_0]
            self.ma_evu[i][claves[i_0]]=ma_sus_evu[i_0]
                 
    def eje_ini(self):
        new_d=copy.deepcopy(self.form_ge_d)
        new_ev=copy.deepcopy(self.form_ge_d)
        self.l_a=["alg_gene","alg_pso"]
        for i in range(len(self.list_alg)):
            da_i=self.cre_da_alg(self.lis_ind[i])
            new_d[self.l_a[i]]=da_i[0]
            new_ev[self.l_a[i]]=da_i[1]
        return new_d,new_ev

    def cre_da_alg(self,nu_ind):
        dict_alg={}
        dict_alg_e={}
        data_ex_i={"data_ex_i":None}
        data_med_ex={"data_med_ex":None}
        data_mec={"data_mec":None}
        lis_d=[data_ex_i,data_med_ex,data_mec]
        lis_tr_d=["data_ex_i","data_med_ex","data_mec"]
        for i in range(len(self.lis_g_d)):
            if self.lis_g_d[i]:
                a=copy.deepcopy(lis_d[i])
                b=copy.deepcopy(lis_d[i])
                nw_d=self.cre_da(nu_ind)
                inf_ev=np.apply_along_axis(self.evu_fun, axis=1, arr=nw_d)
                ve_mod=p0.arreglo(inf_ev,self.ti_opt)
                data_evu={"inf_ob_r":inf_ev,self.ti_opt:ve_mod}
                a[lis_tr_d[i]]=nw_d
                b[lis_tr_d[i]]=data_evu
                dict_alg.update(a) 
                dict_alg_e.update(b)  
        return dict_alg,dict_alg_e
    
    def evu_resu(self):
        claves_0=list(self.ma_ind.keys())
        for i in range(len(claves_0)):
            da_0=self.ma_ind[claves_0[i]]
            claves_1=list(da_0.keys())
            for i_0 in range(len(claves_1)):
                inf_ev=np.apply_along_axis(self.evu_fun, axis=1, arr=da_0[claves_1[i_0]])
                ve_mod=p0.arreglo(inf_ev,self.ti_opt)
                data_evu={"inf_ob_r":inf_ev,self.ti_opt:ve_mod}
                self.ma_evu[claves_0[i]][claves_1[i_0]]=data_evu

    def cre_da(self,ca_ind):
        new_da=np.array([np.random.uniform(lis_lim_i[0], lis_lim_i[1], ca_ind) for lis_lim_i in self.lis_lim])
        new_da=new_da.T
        return new_da
    
    def evual(self,lis_r,lis_r_1):
        pos_opt = np.where(lis_r == 0)[0]
        opt=lis_r_1[pos_opt[0]]
        med_opt=sum(lis_r_1)/len(lis_r_1)
        return pos_opt[0],opt,med_opt
    
    def compara_da(self,ma_opt,ma_med_opt):
        if self.ti_opt=="max":
            nu_max=np.max(ma_opt)
            pos_max=np.argmax(ma_opt)
            nu_max_med=np.max(ma_med_opt)
            pos_max_med=np.argmax(ma_med_opt)
            return nu_max,pos_max,nu_max_med,pos_max_med
        elif self.ti_opt=="min":
            nu_min=np.min(ma_opt)
            pos_min=np.argmin(ma_opt)
            nu_min_med=np.min(ma_med_opt)
            pos_min_med=np.argmin(ma_med_opt)
            return nu_min,pos_min,nu_min_med,pos_min_med
        elif self.ti_opt=="0":
            nu_ce = ma_opt[np.abs(ma_opt).argmin()]
            pos_ce = np.abs(ma_opt - nu_ce).argmin()
            nu_ce_med = ma_opt[np.abs(ma_med_opt).argmin()]
            pos_ce_med = np.abs(ma_med_opt - nu_ce_med).argmin()
            return nu_ce,pos_ce,nu_ce_med,pos_ce_med
        
    def evu_opt(self,opt_ind,nu_opt):
        if self.resu_obt is None:
            self.data_opt=opt_ind
            self.resu_obt=nu_opt
        elif self.ti_opt=="max":
            if self.resu_obt<nu_opt:
                self.data_opt=opt_ind
                self.resu_obt=nu_opt
        elif self.ti_opt=="min": 
            if self.resu_obt>nu_opt:
                self.data_opt=opt_ind
                self.resu_obt=nu_opt
        elif self.ti_opt=="0":
            if np.abs(self.resu_obt)>np.abs(nu_opt):
                self.data_opt=opt_ind
                self.resu_obt=nu_opt
    def evu_fun(self,lis_ind):
        return self.fun_opt(lis_ind)
    def ejecutador(self):
        claves = list(self.list_alg.keys())
        lis_pro=np.array(self.dis_int)/sum(self.dis_int)
        ma_alg=[]
        for i_0 in range(len(claves)):
            ma_alg.append(self.list_alg[claves[i_0]])
        for i in range(self.nu_int):
            nu_r=np.random.choice(len(lis_pro), p=lis_pro)
            da_alg_i={claves[nu_r]:ma_alg[nu_r]}
            self.eje_alg(da_alg_i)
            if self.ti_opt=="max":
                if self.resu_obt>=self.ojt:
                    break
            elif self.ti_opt=="min":
                if self.resu_obt<=self.ojt:
                    break
            elif self.ti_opt=="0":
                if np.abs(self.resu_obt)==self.ojt:
                    break
            if i%self.resu==0:
                print(str(i)+":",self.resu_obt)

    def crea_de_lim(ca_va,lis_nu,lis_tf):
        a_o=np.ones(ca_va)
        a_o=a_o.reshape(a_o.shape[0],-1)
        va_nu=a_o*lis_nu
        va_tf=[]
        for i in range(len(a_o)):
            va_tf.append(lis_tf)
        return va_nu,va_tf
    def guardar(self):
        with open(self.name+".pkl", 'wb') as archivo:
            pickle.dump(self, archivo)
    @classmethod
    def cargar(csl,name):
        with open(name+".pkl", 'rb') as archivo:
            i_c = pickle.load(archivo)
        return i_c




