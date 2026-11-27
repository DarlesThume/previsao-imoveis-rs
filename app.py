import streamlit as st
import pandas as pd
import numpy as np
import joblib
from preparar_dados import ROOT,DATA,OUT,MODELS,GRAPH,FEATURES
import json
from otimizar import predict_bundle
st.set_page_config(page_title='Imóveis RS | RNA',layout='wide')
st.title('Imóveis RS — estimativa com redes neurais')
st.caption('Porto Alegre | Dados reais de ITBI de 2025 e 2026')
st.warning('Estimativa da base de cálculo do ITBI, não do preço efetivo de venda. Não substitui avaliação profissional.')
if not (MODELS/'melhor_rna.joblib').exists(): st.error('Execute preparar_dados.py e treinar.py primeiro.'); st.stop()
@st.cache_resource
def carregar(): return joblib.load(MODELS/'melhor_rna.joblib')
@st.cache_data
def dados(): return pd.read_csv(DATA/'imoveis.csv',dtype={'cep3':str}),pd.read_csv(OUT/'cobertura.csv',dtype={'cep3':str})
b=carregar(); d,c=dados(); t1,t2,t3,t4=st.tabs(['Previsão V1','Desempenho V1','Auditoria','Modelo V2'])
with t1:
    st.write('Modelo: '+b['nome']); tipo=st.selectbox('Tipo',['Apartamento','Casa']); sub=c[(c.tipo==tipo)&(c.n>=5)]; bairro=st.selectbox('Bairro',sorted(sub.bairro.unique())); cep=st.selectbox('Região do CEP (3 primeiros dígitos)',sorted(sub.loc[sub.bairro.eq(bairro),'cep3'].unique())); a=st.number_input('Área privativa (m²)',min_value=1.,value=80.); total=st.number_input('Área construída total (m²)',min_value=1.,value=100.); terreno=st.number_input('Área do terreno (m²)',min_value=0.,value=200.) if tipo=='Casa' else 0.; desconhecido=st.checkbox('Idade desconhecida'); idade=None if desconhecido else st.number_input('Idade do imóvel (anos)',min_value=0,max_value=200,value=15)
    if st.button('Estimar valor',type='primary'):
        if total<a: st.error('A área total deve ser maior ou igual à área privativa.'); st.stop()
        x=pd.DataFrame([[tipo,bairro,cep,a,total,terreno,np.nan if idade is None else idade]],columns=FEATURES); treino=d[(d.split=='treino')&(d.tipo==tipo)&(d.bairro==bairro)&(d.cep3==cep)]; st.caption(f'{len(treino)} registros de treinamento nesta combinação de localização e tipo.')
        if any(x[k].iloc[0]<treino[k].min() or x[k].iloc[0]>treino[k].max() for k in ['area_privativa','area_total','area_terreno']): st.warning('Área fora da faixa observada nesta combinação. Estimativa pode ser pouco confiável.')
        p=float(np.expm1(b['model'].predict(b['pre'].transform(x))+b['center'])[0]); st.metric('Valor fiscal estimado','R$ '+f'{max(p,0):,.2f}'.replace(',','X').replace('.',',').replace('X','.'))
with t2:
    r=json.loads((OUT/'teste.json').read_text()); st.write('Teste temporal independente — '+r['modelo']); cols=st.columns(4)
    for col,k in zip(cols,['R2','MAE','RMSE','MAPE']): col.metric(k,f'{r[k]:,.4f}' if k=='R2' else f'{r[k]:,.2f}')
    st.dataframe(pd.read_csv(OUT/'validacao.csv'),hide_index=True); st.caption('Comparação na validação; seleção pelo menor MAE entre RNAs.')
    for g in sorted(GRAPH.glob('*.png')): st.image(str(g))
    p=pd.read_csv(OUT/'previsoes.csv'); p['erro_absoluto']=(p.real-p.previsto).abs(); st.subheader('Erro por tipo'); st.dataframe(p.groupby('tipo').erro_absoluto.agg(['count','mean','median']))
with t3:
    st.json(json.loads((OUT/'auditoria.json').read_text(encoding='utf-8'))); st.bar_chart(d.bairro.value_counts().head(20)); st.write('Registros por mês'); st.bar_chart(d.groupby(d.data.str[:7]).size())

with t4:
    st.subheader('RNA otimizada — versão 2')
    if not (MODELS/'rna_v2.joblib').exists():
        st.info('Execute py otimizar.py --modo rapido para treinar a versão 2.')
    else:
        @st.cache_resource
        def carregar_v2(): return joblib.load(MODELS/'rna_v2.joblib')
        @st.cache_data
        def dados_v2(): return pd.read_csv(DATA/'imoveis_v2.csv',dtype={'cep3':str,'cep5':str,'cep8':str})
        b2=carregar_v2(); d2=dados_v2(); r2=json.loads((OUT/'teste_v2.json').read_text()); st.write(b2['nome'])
        cols=st.columns(4)
        for col,k,meta in zip(cols,['R2','MAE','RMSE','MAPE'],[.85,90000,300000,15]): col.metric(k,f'{r2[k]:,.4f}' if k=='R2' else f'{r2[k]:,.2f}'); col.caption(f'Meta: {meta} | '+('Atingida' if (r2[k]>=meta if k=='R2' else r2[k]<=meta) else 'Não atingida'))
        st.caption('Teste retrospectivo de 2026; não constitui confirmação independente da nova versão.')
        q=d2[d2.split.eq('treino')]; tipo2=st.selectbox('Tipo de imóvel',sorted(q.tipo.unique()),key='v2_tipo'); q=q[q.tipo.eq(tipo2)]; bairro2=st.selectbox('Bairro',sorted(q.bairro.unique()),key='v2_bairro'); q=q[q.bairro.eq(bairro2)]; rua=st.selectbox('Logradouro',sorted(q.rua.unique()),key='v2_rua'); q=q[q.rua.eq(rua)]; cep8=st.selectbox('CEP',sorted(q.cep8.unique()),key='v2_cep'); subtipo=st.selectbox('Categoria residencial',sorted(q.subtipo.unique()),key='v2_subtipo'); a2=st.number_input('Área privativa V2 (m²)',min_value=1.,value=80.); t2a=st.number_input('Área total V2 (m²)',min_value=1.,value=100.); l2=st.number_input('Área terreno V2 (m²)',min_value=0.,value=200.) if tipo2=='Casa' else 0.; unknown=st.checkbox('Idade desconhecida V2'); i2=np.nan if unknown else st.number_input('Idade V2',min_value=0,max_value=200,value=15)
        if st.button('Estimar com V2'):
            if t2a<a2: st.error('Área total menor que privativa.')
            else:
                x=pd.DataFrame([dict(tipo=tipo2,bairro=bairro2,cep3=cep8[:3],cep5=cep8[:5],cep8=cep8,rua=rua,subtipo=subtipo,area_privativa=a2,area_total=t2a,area_terreno=l2,idade=i2)]); p=float(predict_bundle(b2,x)[0]); st.metric('Valor fiscal estimado V2',f'R$ {p:,.2f}'); n=len(q[q.cep8.eq(cep8)]); st.caption(f'{n} registros históricos neste logradouro e CEP.');
                if n<5 or any(x[k].iloc[0]<q[k].min() or x[k].iloc[0]>q[k].max() for k in ['area_privativa','area_total','area_terreno']): st.warning('Cobertura reduzida ou área fora da faixa histórica; maior incerteza.')
        st.dataframe(pd.read_csv(OUT/'validacao_v2.csv'),hide_index=True)
        for k in ['tipo','bairro','faixa']: st.write('Erros por '+k); st.dataframe(pd.read_csv(OUT/f'erros_v2_{k}.csv'),hide_index=True)
        for g in sorted(GRAPH.glob('*_v2.png')): st.image(str(g))
