# Lab8 - Agente Supervisor + Subagentes Especializados

# ============================================================
#  EXEMPLO DIDÁTICO — Agente Supervisor + 2 Subagentes
#  Framework: LangGraph  |  Modelo: Groq (gratuito)
# ============================================================
#
#  PRÉ-REQUISITOS:
#    pip install langgraph langchain langchain-groq langgraph-supervisor python-dotenv
#
#  Crie um arquivo .env na mesma pasta com o conteúdo:
#    GROQ_API_KEY=gsk_...
#
# ============================================================

from dotenv import load_dotenv

load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

# ------------------------------------------------------------
# 1. MODELO BASE
# ------------------------------------------------------------
# llama3-groq-70b-8192-tool-use-preview é otimizado para
# tool-calling no Groq — evita erros de JSON malformado.

llm = ChatGroq(model="llama-3.3-70b-versatile")

# ============================================================
# 2. FERRAMENTAS
# ============================================================

# ---------- Ferramentas do Subagente de Pesquisa ----------

@tool
def buscar_na_web(query: str) -> str:
    """
    Busca informações textuais sobre um tema.
    Use para perguntas sobre conceitos, fatos e definições.
    """
    resultados = {
        "python":    "Python é uma linguagem criada por Guido van Rossum em 1991. Muito usada em IA, ciência de dados e web.",
        "langgraph": "LangGraph é um framework para construir sistemas multi-agente stateful, representando workflows como grafos.",
        "groq":      "Groq é uma empresa de chips de IA que oferece inferência de LLMs de forma extremamente rápida e gratuita via API.",
        "default":   f"Informação encontrada sobre '{query}': tópico com vasta literatura disponível.",
    }
    chave = next((k for k in resultados if k in query.lower()), "default")
    return resultados[chave]

# Ciclo da Função (tool) buscar_na_web:
# 1. Você pergunta: "O que é Python?"
#         ↓
# 2. LLM lê a docstring e decide:
#    "vou chamar buscar_na_web com query='Python'"
#         ↓
# 3. Python executa buscar_na_web("Python")
#    → retorna: "Python é uma linguagem criada por Guido van Rossum..."
#         ↓
# 4. Esse resultado é enviado de volta ao LLM
#         ↓
# 5. LLM usa o resultado para formular a resposta final ao usuário


@tool
def resumir_texto(texto: str) -> str:
    """
    Resume um texto longo em até 50 palavras.
    Útil após buscar informações extensas.
    """
    palavras = texto.split()
    if len(palavras) <= 50:
        return texto
    return " ".join(palavras[:50]) + "..."

# Ciclo da Função (tool) resumir_texto:
# 1. Você pergunta: "Me explique o que é Python resumidamente"
#         ↓
# 2. LLM lê a docstring de buscar_na_web e resumir_texto
#    Decide: "primeiro vou buscar, depois resumir"
#         ↓
# 3. Python executa buscar_na_web("Python")
#    → retorna: "Python é uma linguagem criada por Guido van Rossum
#      em 1991. Muito usada em IA, ciência de dados e web."
#         ↓
# 4. LLM recebe esse resultado
#    Decide: "o texto veio extenso, vou chamar resumir_texto"
#         ↓
# 5. Python executa resumir_texto("Python é uma linguagem...")
#    → conta as palavras: 18 palavras → menor que 50
#    → retorna o texto inteiro sem cortar
#         ↓
# 6. LLM recebe o texto resumido e formula a resposta final

# ---------- Ferramentas do Subagente de Cálculo ----------

@tool
def calcular(expressao: str) -> str:
    """
    Avalia uma expressão matemática simples.
    Use apenas operadores basicos: +, -, *, /
    Exemplos: '2 + 2', '10 * 3.5', '100 / 4'
    """
    try:
        resultado = eval(expressao, {"__builtins__": {}}, {})
        return f"Resultado: {resultado}"
    except Exception as e:
        return f"Erro ao calcular '{expressao}': {e}"

# Ciclo da Função (tool) calcular:
# 1. Você digita: "Quanto é 10 * 3.5?"
#         ↓
# 2. Supervisor (LLM)
#    → "é cálculo, vou chamar subagente_calculo"
#         ↓
# 3. Subagente_calculo (LLM) — 1ª chamada
#    → lê a docstring de calcular
#    → decide: "vou chamar calcular com expressao='10 * 3.5'"
#         ↓
# 4. Python executa calcular("10 * 3.5")
#    → eval("10 * 3.5", {"__builtins__": {}}, {})
#    → retorna: "Resultado: 35.0"
#         ↓
# 5. Subagente_calculo (LLM) — 2ª chamada
#    → recebe "Resultado: 35.0"
#    → formula: "10 * 3.5 = 35.0"
#         ↓
# 6. Supervisor (LLM)
#    → recebe resposta do subagente
#    → entrega ao usuário

@tool
def converter_celsius_fahrenheit(celsius: float) -> str:
    """
    Converte uma temperatura de Celsius para Fahrenheit.
    Exemplo: celsius=37 retorna '37 celsius = 98.6 fahrenheit'
    """
    fahrenheit = round(celsius * 9 / 5 + 32, 2)
    return f"{celsius} celsius = {fahrenheit} fahrenheit"

# Ciclo da Função (tool) converter_celsius_fahrenheit:
# 1. Você digita: "Quanto é 37 celsius em fahrenheit?"
#         ↓
# 2. Supervisor (LLM)
#    → "é conversão de unidade, vou chamar subagente_calculo"
#         ↓
# 3. Subagente_calculo (LLM) — 1ª chamada
#    → lê as docstrings de todas as suas tools
#    → descarta calcular, converter_km_milhas, converter_kg_libras
#    → escolhe converter_celsius_fahrenheit
#    → extrai o número 37 da pergunta
#    → chama: converter_celsius_fahrenheit(celsius=37.0)
#         ↓
# 4. Python executa — sem LLM, sem rede, sem nada externo
#    → fahrenheit = round(37 * 9 / 5 + 32, 2)
#    → fahrenheit = round(98.6, 2)
#    → retorna: "37 celsius = 98.6 fahrenheit"
#         ↓
# 5. Subagente_calculo (LLM) — 2ª chamada
#    → recebe "37 celsius = 98.6 fahrenheit"
#    → formula resposta: "37°C equivale a 98.6°F"
#         ↓
# 6. Supervisor (LLM)
#    → consolida e entrega ao usuário

@tool
def converter_fahrenheit_celsius(fahrenheit: float) -> str:
    """
    Converte uma temperatura de Fahrenheit para Celsius.
    Exemplo: fahrenheit=98.6 retorna '98.6 fahrenheit = 37.0 celsius'
    """
    celsius = round((fahrenheit - 32) * 5 / 9, 2)
    return f"{fahrenheit} fahrenheit = {celsius} celsius"


@tool
def converter_km_milhas(km: float) -> str:
    """
    Converte quilometros para milhas.
    Exemplo: km=250 retorna '250 km = 155.34 milhas'
    """
    milhas = round(km * 0.621371, 2)
    return f"{km} km = {milhas} milhas"


@tool
def converter_kg_libras(kg: float) -> str:
    """
    Converte quilogramas para libras.
    Exemplo: kg=70 retorna '70 kg = 154.32 libras'
    """
    libras = round(kg * 2.20462, 2)
    return f"{kg} kg = {libras} libras"


# ============================================================
# 3. SUBAGENTES
# ============================================================

subagente_pesquisa = create_react_agent(
    model=llm,
    tools=[buscar_na_web, resumir_texto],
    prompt=(
        "Você é um especialista em pesquisa de informações textuais. " # define o papel do subagente
        "Use as ferramentas buscar_na_web e resumir_texto. "           # direciona o comportamento do subagente
        "NUNCA faça cálculos ou conversões numéricas."                 # impede invasão de escopo
    ),
    name="subagente_pesquisa",
)

# prompt - define restrições do agente; palavras em caixa alta são reforços fortes para o modelo seguir as instruções.

subagente_calculo = create_react_agent(
    model=llm,
    tools=[calcular, converter_celsius_fahrenheit,
           converter_fahrenheit_celsius, converter_km_milhas,
           converter_kg_libras],
    prompt=(
        "Você é um especialista em cálculos e conversão de unidades. "
        "Use as ferramentas disponíveis para responder com precisão. "
        "NUNCA busque informações textuais ou conceituais."
    ),
    name="subagente_calculo",
)

# ============================================================
# 4. SUPERVISOR
# ============================================================

supervisor = create_supervisor(
    agents=[subagente_pesquisa, subagente_calculo],
    model=llm,
    prompt=(
        "Você é um supervisor que delega tarefas a dois especialistas:\n"
        "- subagente_pesquisa: para buscar informações textuais e conceitos\n"
        "- subagente_calculo: para calculos matematicos e conversao de unidades\n\n"
        "Se a pergunta tiver parte textual E parte numerica, "
        "chame cada agente separadamente e consolide as respostas."
    ),
    output_mode="last_message",
).compile()

# ============================================================
# 5. EXECUÇÃO
# ============================================================

def perguntar(pergunta: str) -> str:
    print(f"\n{'='*60}")
    print(f"PERGUNTA: {pergunta}")
    print('='*60)
    resultado = supervisor.invoke({
        "messages": [{"role": "user", "content": pergunta}]
    })
    resposta = resultado["messages"][-1].content
    print(f"RESPOSTA: {resposta}")
    print()
    print()
    return resposta


if __name__ == "__main__":

    print("Agente pronto! Digite 'sair' para encerrar.\n")

    while True:
        pergunta = input("Você: ").strip()

        if not pergunta:
            continue

        if pergunta.lower() == "sair":
            print("Encerrando...")
            break

        perguntar(pergunta)

# Ciclo Completo do Agente Supervisor + Subagentes
##################################################
# Você: "Me explique o que é Python resumidamente"
#         ↓
# SUPERVISOR
#   → "é uma pergunta textual, vou chamar subagente_pesquisa"
#         ↓
# SUBAGENTE_PESQUISA (ReAct loop)
#   → lê docstrings das suas tools
#   → "vou chamar buscar_na_web"
#         ↓
#   Python executa buscar_na_web("Python")
#   → retorna o texto
#         ↓
# SUBAGENTE_PESQUISA (ReAct loop — continua)
#   → "o texto veio longo, vou chamar resumir_texto"
#         ↓
#   Python executa resumir_texto("Python é uma linguagem...")
#   → retorna o resumo
#         ↓
# SUBAGENTE_PESQUISA
#   → "tenho o resultado, vou responder"
#         ↓
# SUPERVISOR
#   → recebe a resposta do subagente
#   → consolida e entrega ao usuário

# Padrão Reason + Acti (ReAct):
###############################
# Thought:  "o usuário quer saber sobre Python, vou buscar"
# Action:   buscar_na_web(query="Python")
# Observation: "Python é uma linguagem..."
# Thought:  "o texto é curto, não precisa resumir, tenho a resposta"
# Answer:   "Python é uma linguagem criada por..."

# Guardrail deste exemplo:
##########################
# O subagente de pesquisa NUNCA deve fazer cálculos, e o subagente de cálculo NUNCA deve buscar informações textuais.
# O supervisor é responsável por garantir que cada subagente atue dentro do seu escopo definido.
# Isso foi feito como?
# . A palavra NUNCA em caixa alta no prompt de cada subagente é um reforço forte para o modelo seguir essa regra.
# . Tools restritas para cada subagente: o subagente de pesquisa só tem ferramentas de busca e resumo, 
#   enquanto o subagente de cálculo só tem ferramentas de cálculo e conversão.

# LangGraph:
############
# invoke({"messages": [pergunta]})
#         ↓
# [NÓ: supervisor]
#   → LLM lê o estado (a pergunta)
#   → decide: "chamar subagente_pesquisa"
#   → escreve no estado: {"next": "subagente_pesquisa"}
#         ↓
# [ARESTA CONDICIONAL]
#   → LangGraph lê {"next": "subagente_pesquisa"}
#   → roteia para o nó correto
#         ↓
# [NÓ: subagente_pesquisa]  ← ciclo ReAct interno
#   → LLM lê o estado
#   → chama buscar_na_web → resultado volta pro estado
#   → LLM formula resposta
#   → escreve resposta no estado
#         ↓
# [NÓ: supervisor]
#   → LLM lê o estado (inclui resposta do subagente)
#   → decide: "tenho tudo, vou responder"
#   → escreve resposta final no estado
#         ↓
# END → retorna o estado completo