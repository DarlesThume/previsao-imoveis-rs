# Previsão de imóveis RS
Projeto de regressão supervisionada com MLP (scikit-learn), dados reais do ITBI de Porto Alegre enviados pelo usuário, 2025–2026. Prediz **base de cálculo fiscal**, não preço de venda. Não representa outros municípios.

## Windows / VS Code / Python 3.13
Extraia a pasta inteira. Abra-a no VS Code e execute no PowerShell:

    py -m pip install -r requirements.txt
    py -m streamlit run app.py

O modelo rápido, base tratada e gráficos já estão incluídos. Para reproduzir:

    py preparar_dados.py
    py treinar.py --modo rapido
    py -m streamlit run app.py

Para experimentar mais arquiteturas, Tanh, taxa de aprendizado e regularização:

    py treinar.py --modo completo

Não use o teste para escolher parâmetros. O modo completo substitui os resultados anteriores; compare configurações pela validação. O teste já foi consultado neste projeto; para futuras otimizações, idealmente reserve dados posteriores inéditos.

## Metodologia
Guias individuais, impressas, com pagamento informado e transmissão integral; casas e apartamentos; áreas e valores positivos, sem corte arbitrário de preços altos. Área de terreno de apartamento é zero por convenção. Ano ausente é imputado com mediana do treino e indicador. Divisão temporal por estimativa, com pagamentos disponíveis antes do fim do treino e da validação. Identidades por matrícula/zona (ou endereço se ausentes) não cruzam os conjuntos; não são variáveis do modelo. O mesmo imóvel pode aparecer mais de uma vez dentro de uma partição. CEP de 3 dígitos e bairro são codificados; áreas/idade transformadas e padronizadas; alvo logarítmico centralizado; Adam, perda quadrática em log, early stopping por MAE de validação. Referências mediana e Ridge. A escolha da RNA é feita por MAE de validação; o teste é aplicado à vencedora. R² não é acurácia percentual. MAPE é média dos erros relativos absolutos. Dados fiscais, seleção de guias pagas e exclusão de guias múltiplas podem gerar viés. Não há garantia de valor de mercado, nem dados de quartos, qualidade construtiva ou vagas. Novembro de 2026 está incompleto. O app restringe combinações de tipo, bairro e CEP a pelo menos 5 exemplos no treino; isso não garante precisão.

## Arquivos
- dados/brutos: ZIPs originais enviados (fonte: Prefeitura de Porto Alegre, https://dadosabertos.poa.br/dataset/itbi). Contêm identificadores imobiliários; não publique indiscriminadamente.
- dados/processados: CSV sem endereços ou matrículas individuais.
- resultados: auditoria, métricas, curvas e previsões do teste.
- modelos: modelo treinado (joblib; carregue apenas arquivos confiáveis).
- graficos: gráficos PNG.

Treinamento e preparação executados no ambiente de criação. Interface fornecida, mas não validada em navegador Windows. Dependências podem exigir instalação de wheels compatíveis.

# Versão 2 — otimização
Extraia em uma pasta separada. A versão 1 está preservada. Instale com `py -m pip install -r requirements.txt`. Abra `py -m streamlit run app.py` e selecione a aba Modelo V2. O modelo V2 rápido já está treinado. Para repetir: `py otimizar.py --modo rapido`. Para ampliar a busca: `py otimizar.py --modo completo`. Reinicie o Streamlit após treinar. Não execute treinar.py para otimizar V2 (ele treina V1).

A V2 usa CEP completo, logradouro, subtipo residencial, razões de áreas e referências históricas suavizadas de valor por m². As referências de treino são calculadas em cinco folds agrupados pela identidade do imóvel; validação e teste recebem referências apenas do treino. Redes gerais e especializadas são comparadas, assim como ensemble. O critério de seleção é a média dos erros normalizados pelas quatro metas (MAE/90000, RMSE/300000, MAPE/15 e (1-R²)/0,15). Calibração e seleção exclusivamente na validação. O conjunto de teste já foi consultado na V1, portanto a comparação é retrospectiva e requer novos dados para confirmação independente. A base permanece de valores fiscais de Porto Alegre.

Resultados rápidos V2: R² 0,815515; MAE R$ 116.766,35; RMSE R$ 341.453,45; MAPE 25,0019%. Nenhuma meta atingida. O modo completo não foi executado no ambiente de entrega. Relatórios em resultados/*v2* e gráficos em graficos/*v2*. A interface exige logradouro e CEP conhecidos no treino e alerta sobre cobertura limitada. A V2 não estima preços efetivos de venda.
