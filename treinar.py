import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='2'
import argparse, copy, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,mean_absolute_percentage_error
from preparar_dados import *

def metrics(y,p): return dict(MAE=mean_absolute_error(y,p),RMSE=mean_squared_error(y,p)**.5,R2=r2_score(y,p),MAPE=100*mean_absolute_percentage_error(y,p))
def prep(): return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=5),CAT),('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),FunctionTransformer(np.log1p),StandardScaler()),NUM)])
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--modo',choices=['rapido','completo'],default='rapido'); args=ap.parse_args()
    d=pd.read_csv(DATA/'imoveis.csv',dtype={'cep3':str}); tr,va,te=[d[d.split.eq(s)] for s in ['treino','validacao','teste']]; X,y=tr[FEATURES],tr.valor; V,w=va[FEATURES],va.valor
    pre=prep(); A=pre.fit_transform(X); B=pre.transform(V); rows=[]; histories={}; candidates={}
    for name,m in [('Mediana',DummyRegressor(strategy='median')),('Ridge',Ridge(alpha=10))]:
        m.fit(A,np.log1p(y)); p=np.expm1(m.predict(B)).clip(0); rows.append({'modelo':name,**metrics(w,p)})
    configs=[('RNA 32',(32,),'relu',.001,.001),('RNA 32-16',(32,16),'relu',.001,.001),('RNA 64-32',(64,32),'relu',.001,.001),('RNA 128-64-32',(128,64,32),'relu',.001,.001)]
    if args.modo=='completo': configs += [('RNA 256-128-64',(256,128,64),'relu',.001,.001),('RNA Tanh',(64,32),'tanh',.001,.001),('RNA LR menor',(64,32),'relu',.0003,.001),('RNA regularizada',(64,32),'relu',.001,.01)]
    for name,shape,act,lr,alpha in configs:
        m=MLPRegressor(hidden_layer_sizes=shape,activation=act,learning_rate_init=lr,alpha=alpha,batch_size=128,random_state=42); best=float('inf'); patience=0; hist=[]
        center=float(np.log1p(y).mean()); target=np.log1p(y)-center
        for epoch in range(1, (35 if args.modo=='rapido' else 100)+1):
            m.partial_fit(A,target); p=np.expm1(m.predict(B)+center).clip(0); score=mean_absolute_error(w,p); hist.append({'epoca':epoch,'loss_treino_log':m.loss_,'mae_validacao':score})
            if score<best: best=score; saved=copy.deepcopy(m); patience=0
            else: patience+=1
            if patience>=10: break
        candidates[name]=(saved,center); histories[name]=hist; rows.append({'modelo':name,**metrics(w,np.expm1(saved.predict(B)+center).clip(0))}); print(name,round(best),flush=True)
    table=pd.DataFrame(rows).sort_values('MAE'); table.to_csv(OUT/'validacao.csv',index=False); name=table[table.modelo.str.startswith('RNA')].iloc[0].modelo; m,center=candidates[name]; p=np.expm1(m.predict(pre.transform(te[FEATURES]))+center).clip(0); result={'modelo':name,**metrics(te.valor,p)}; (OUT/'teste.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); joblib.dump({'pre':pre,'model':m,'center':center,'nome':name},MODELS/'melhor_rna.joblib'); tr.groupby(['tipo','bairro','cep3']).size().rename('n').reset_index().to_csv(OUT/'cobertura.csv',index=False)
    pd.DataFrame({'real':te.valor,'previsto':p,'tipo':te.tipo,'bairro':te.bairro}).to_csv(OUT/'previsoes.csv',index=False)
    for n,h in histories.items(): pd.DataFrame(h).to_csv(OUT/(n.replace(' ','_')+'.csv'),index=False)
    plt.figure(); plt.barh(table.modelo,table.MAE); plt.xlabel('MAE validação (R$)'); plt.tight_layout(); plt.savefig(GRAPH/'comparacao.png'); plt.close()
    for key,label in [('mae_validacao','MAE validação (R$)'),('loss_treino_log','Perda treino (log)')]:
        plt.figure()
        for n,h in histories.items():
            t=pd.DataFrame(h); plt.plot(t.epoca,t[key],label=n)
        plt.xlabel('Época'); plt.ylabel(label); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(GRAPH/(key+'.png')); plt.close()
    plt.figure(); plt.scatter(te.valor,p,s=5,alpha=.25); mx=max(te.valor.max(),p.max()); plt.plot([0,mx],[0,mx]); plt.xscale('log'); plt.yscale('symlog'); plt.xlabel('Real (R$)'); plt.ylabel('Previsto (R$)'); plt.tight_layout(); plt.savefig(GRAPH/'real_previsto.png'); plt.close()
    plt.figure(); plt.hist(p-te.valor,bins=80); plt.xlabel('Erro (R$)'); plt.tight_layout(); plt.savefig(GRAPH/'erros.png'); plt.close(); print(result)
if __name__=='__main__': main()
