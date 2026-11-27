from pathlib import Path
import pandas as pd
import numpy as np
import json
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'dados'/'processados'; OUT=ROOT/'resultados'; MODELS=ROOT/'modelos'; GRAPH=ROOT/'graficos'
for p in (DATA,OUT,MODELS,GRAPH): p.mkdir(parents=True,exist_ok=True)
CAT=['tipo','bairro','cep3']; NUM=['area_privativa','area_total','area_terreno','idade']; FEATURES=CAT+NUM

def preparar():
    x=pd.concat([pd.read_csv(ROOT/'dados'/'brutos'/f'itbi-{y}.zip',sep=';',dtype=str) for y in (2025,2026)],ignore_index=True)
    audit={'originais':len(x),'ausentes_percentual':(x.isna().mean()*100).round(2).to_dict()}
    x=x.drop_duplicates(); audit['sem_duplicatas_exatas']=len(x)
    x=x[~x.numero_guia.duplicated(False)].copy(); audit['guias_individuais']=len(x)
    x=x[x.situacao.eq('Impressa') & x.data_pagamento.notna() & pd.to_numeric(x.perc_transmitido,errors='coerce').eq(100)].copy(); audit['guias_pagas_integrais_impressas']=len(x)
    f=x.finalidade_construcao.fillna(''); x=x[f.isin(['APARTAMENTO','APARTAMENTO DE COBERTURA']) | f.str.startswith('RESIDENCIA')].copy()
    x['tipo']=np.where(x.finalidade_construcao.str.startswith('APARTAMENTO'),'Apartamento','Casa'); audit['residenciais']=len(x)
    x['data']=pd.to_datetime(x.data_estimativa,errors='coerce'); x['pagamento']=pd.to_datetime(x.data_pagamento,errors='coerce')
    for a,b in [('base_de_calculo','valor'),('area_constr_privativa','area_privativa'),('area_constr_total','area_total'),('area_total_terreno','area_terreno')]: x[b]=pd.to_numeric(x[a],errors='coerce')
    x['idade']=x.data.dt.year-pd.to_numeric(x.ano_construcao,errors='coerce'); x.loc[~x.idade.between(0,200),'idade']=np.nan
    x['cep3']=x.cep.str.extract(r'^(\d{3})',expand=False); x['bairro']=x.bairro.str.strip(); x.loc[x.tipo.eq('Apartamento'),'area_terreno']=0
    x=x[x.data.notna() & x.pagamento.notna() & x.valor.gt(0) & x.area_privativa.gt(0) & x.area_total.ge(x.area_privativa-0.1) & x.area_terreno.ge(0) & x.bairro.notna() & x.cep3.notna()].copy(); audit['validos']=len(x)
    # Identidade somente para impedir repetição entre conjuntos; não entra no modelo.
    x['grupo']=x.n_zona_reg_imoveis.fillna('')+'|'+x.n_matricula_reg_imoveis.fillna(''); missing=x.n_matricula_reg_imoveis.isna()|x.n_zona_reg_imoveis.isna(); x.loc[missing,'grupo']=x.loc[missing,['logradouro','n_endereco','n_unidade','complemento_endereco']].fillna('').agg('|'.join,axis=1)
    x=x.sort_values('data'); x['split']=np.select([x.data.lt('2026-01-01') & x.pagamento.lt('2026-01-01'),x.data.between('2026-01-01','2026-05-31') & x.pagamento.lt('2026-06-01'),x.data.ge('2026-06-01')],['treino','validacao','teste'],default='excluir')
    x=x[x.split.ne('excluir')].copy(); test=set(x.loc[x.split.eq('teste'),'grupo']); val=set(x.loc[x.split.eq('validacao'),'grupo']); x=x[~((x.split.ne('teste') & x.grupo.isin(test)) | (x.split.eq('treino') & x.grupo.isin(val)))].copy()
    audit['particoes']=x.split.value_counts().to_dict(); audit['tipos']=x.tipo.value_counts().to_dict(); audit['bairros']=int(x.bairro.nunique()); audit['mediana']=float(x.valor.median()); audit['periodo']=[str(x.data.min().date()),str(x.data.max().date())]
    x[FEATURES+['valor','data','split']].to_csv(DATA/'imoveis.csv',index=False); (OUT/'auditoria.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(audit,ensure_ascii=False,indent=2)); return x
if __name__=='__main__': preparar()
