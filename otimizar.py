import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='2'
import argparse, copy, json, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from preparar_dados import preparar, DATA, OUT, MODELS, GRAPH, FEATURES
from treinar import metrics
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
KEYS=[['tipo'],['tipo','bairro'],['tipo','cep5'],['tipo','cep8'],['tipo','bairro','rua'],['subtipo','bairro']]
CATS=['tipo','bairro','cep3','cep5','subtipo']
NUMS=['area_privativa','area_total','area_terreno','idade']
def enriquecer(x):
    d=x[FEATURES+['valor','data','split','grupo']].copy()
    d['cep8']=x.cep.str.extract(r'^(\d{8})',expand=False).fillna('DESCONHECIDO'); d['cep5']=d.cep8.str[:5]; d['rua']=x.logradouro.fillna('DESCONHECIDO').str.strip().str.upper(); d['subtipo']=x.finalidade_construcao
    return d.reset_index(drop=True)
def chaves(d,cols): return d[cols].fillna('DESCONHECIDO').astype(str).agg('|'.join,axis=1)
def fit_refs(d):
    z=np.log(d.valor.to_numpy()/d.area_privativa.to_numpy()); maps=[]
    for cols in KEYS: maps.append(pd.DataFrame({'k':chaves(d,cols).to_numpy(),'z':z}).groupby('k').z.agg(['sum','count']))
    return float(z.mean()),maps
def features(d,refs):
    g,maps=refs; f=d[CATS+NUMS].copy(); a=d.area_privativa.clip(lower=1); t=d.area_total.clip(lower=1); l=d.area_terreno.clip(lower=0)
    for c in NUMS: f[c]=np.log1p(d[c].clip(lower=0))
    f['razao_total']=np.log(t/a); f['razao_terreno']=np.log1p(l/a); f['area_extra']=np.log1p((t-a).clip(lower=0)); f['idade_ausente']=d.idade.isna().astype(float)
    parent=np.full(len(d),g)
    for i,(cols,tab) in enumerate(zip(KEYS,maps)):
        k=chaves(d,cols); n=k.map(tab['count']).fillna(0).to_numpy(); s=k.map(tab['sum']).fillna(0).to_numpy(); v=(s+8*parent)/(n+8); f[f'ref{i}']=v; f[f'n{i}']=np.log1p(n)
        if i==1: parent=v
    f['prior']=np.log(a)+f.ref1
    return f
def predict_bundle(b,d):
    f=features(d,b['refs']); A=b['pre'].transform(f); p=[]
    for item in b['models']:
        z=item['general'].predict(A)
        for tipo,m in item['special'].items():
            mask=d.tipo.to_numpy()==tipo
            if mask.any(): z[mask]=.35*z[mask]+.65*m.predict(A[mask])
        p.append(np.exp(np.clip(z+f.prior.to_numpy(),0,22)))
    return np.mean(p,axis=0)*b['factor']
def score(y,p):
    m=metrics(y,p); return (m['MAE']/90000+m['RMSE']/300000+m['MAPE']/15+max(0,1-m['R2'])/.15)/4
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--modo',choices=['rapido','completo'],default='rapido'); args=parser.parse_args()
    d=enriquecer(preparar()); d.drop(columns='grupo').to_csv(DATA/'imoveis_v2.csv',index=False); tr,va,te=[d[d.split.eq(s)].reset_index(drop=True) for s in ['treino','validacao','teste']]
    chunks=[]
    for i,j in GroupKFold(5).split(tr,groups=tr.grupo): chunks.append(features(tr.iloc[j],fit_refs(tr.iloc[i])))
    F=pd.concat(chunks).sort_index(); refs=fit_refs(tr); V=features(va,refs); nums=[c for c in F if c not in CATS]; pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=8),CATS),('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums)]); A=pre.fit_transform(F); B=pre.transform(V)
    y=np.log(tr.valor.to_numpy())-F.prior.to_numpy(); w=va.valor.to_numpy(); prior=V.prior.to_numpy(); rows=[]; candidates=[]; histories=[]
    configs=[((64,32),.001,42),((128,64,32),.001,43)]
    if args.modo=='completo': configs += [((256,128,64),.0005,45),((64,32),.0003,46),((128,64,32),.001,47)]
    def fit(mask,vmask,shape,lr,seed,name):
        m=MLPRegressor(hidden_layer_sizes=shape,learning_rate_init=lr,alpha=.01,batch_size=128,random_state=seed); best=float('inf'); stale=0; saved=None
        for e in range(1,(35 if args.modo=='rapido' else 120)+1):
            m.partial_fit(A[mask],y[mask]); p=np.exp(np.clip(m.predict(B[vmask])+prior[vmask],0,22)); s=score(w[vmask],p); histories.append({'modelo':name,'epoca':e,'loss':m.loss_,'MAE':metrics(w[vmask],p)['MAE'],'score':s})
            if s<best: best=s; saved=copy.deepcopy(m); stale=0
            else: stale+=1
            if stale>=8: break
        return saved
    def register(name,items):
        b={'refs':refs,'pre':pre,'models':items,'factor':1.,'nome':name}; p=predict_bundle(b,va); opts=[.95,1.,1.05,1.10]; b['factor']=min(opts,key=lambda f:score(w,p*f)); p*=b['factor']; r={'modelo':name,**metrics(w,p),'score':score(w,p)}; rows.append(r); candidates.append(b); print(r,flush=True)
    for shape,lr,seed in configs:
        name='RNA '+str(shape)+' seed '+str(seed); m=fit(np.ones(len(tr),bool),np.ones(len(va),bool),shape,lr,seed,name); register(name,[{'general':m,'special':{}}]); sp={}
        for tipo in ['Casa','Apartamento']: sp[tipo]=fit(tr.tipo.eq(tipo).to_numpy(),va.tipo.eq(tipo).to_numpy(),(64,32),lr,seed,name+' '+tipo)
        register(name+' especializada',[{'general':m,'special':sp}])
    best_indices=sorted(range(len(rows)),key=lambda i:rows[i]['score'])[:3]; register('Ensemble top 3',[candidates[i]['models'][0] for i in best_indices]); best=min(range(len(rows)),key=lambda i:rows[i]['score']); b=candidates[best]; p=predict_bundle(b,te); result={'modelo':b['nome'],**metrics(te.valor,p)}; print('TESTE RETROSPECTIVO',result,flush=True)
    joblib.dump(b,MODELS/'rna_v2.joblib',compress=3); pd.DataFrame(rows).sort_values('score').to_csv(OUT/'validacao_v2.csv',index=False); pd.DataFrame(histories).to_csv(OUT/'historico_v2.csv',index=False); (OUT/'teste_v2.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    e=te[['tipo','bairro','valor']].copy(); e['previsto']=p; e['faixa']=pd.cut(e.valor,[0,200000,400000,800000,1500000,np.inf]); e['erro_abs']=abs(e.valor-p); e['erro_pct']=100*e.erro_abs/e.valor; e.to_csv(OUT/'previsoes_v2.csv',index=False)
    for col in ['tipo','bairro','faixa']: e.groupby(col,observed=True).agg(n=('valor','size'),MAE=('erro_abs','mean'),MAPE=('erro_pct','mean')).to_csv(OUT/f'erros_v2_{col}.csv')
    plt.figure(figsize=(9,5)); t=pd.DataFrame(rows).sort_values('score'); plt.barh(t.modelo,t.MAE); plt.xlabel('MAE de validação (R$)'); plt.tight_layout(); plt.savefig(GRAPH/'comparacao_v2.png'); plt.close()
    plt.figure(); plt.scatter(te.valor,p,s=5,alpha=.25); lo=min(te.valor.min(),p.min()); hi=max(te.valor.max(),p.max()); plt.plot([lo,hi],[lo,hi]); plt.xscale('log'); plt.yscale('log'); plt.xlabel('Real'); plt.ylabel('Previsto'); plt.tight_layout(); plt.savefig(GRAPH/'real_previsto_v2.png'); plt.close()
if __name__=='__main__': main()
