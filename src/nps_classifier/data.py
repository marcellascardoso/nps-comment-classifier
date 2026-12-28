"""Synthetic NPS-style comment generator (Brazilian Portuguese).

The data is 100% artificial: comments are assembled from templates about a
fictional online-services company. No real customer or employer data is used.

To make the task realistic (and the metrics honest), the generator injects:
  * typos and informal writing,
  * comments that mix two topics (label = main topic),
  * vague comments with no real signal ("ok", "tudo bem"), labelled at random.
Vague comments cap the achievable accuracy below 100%, exactly like in real life.
"""

from __future__ import annotations

import random

import pandas as pd

CATEGORIES: dict[str, list[str]] = {
    "atendimento": [
        "o atendimento foi muito demorado",
        "fui muito bem atendida pela equipe de suporte",
        "ninguém responde meus chamados",
        "o suporte resolveu meu problema rapidamente",
        "a atendente foi educada e atenciosa",
        "fiquei horas esperando no chat sem retorno",
        "a central de ajuda nunca resolve nada",
        "o time de suporte é muito prestativo",
        "precisei abrir três protocolos para ser atendido",
        "o atendimento por telefone é péssimo",
        "me trataram com muito respeito no suporte",
        "demoraram dias para responder meu e-mail",
    ],
    "preco": [
        "o valor da mensalidade está muito caro",
        "o preço não compensa pelo que é entregue",
        "achei o custo-benefício excelente",
        "as parcelas cabem no meu bolso",
        "o plano é caro comparado aos concorrentes",
        "gostaria de mais descontos para clientes antigos",
        "o preço subiu e não houve melhoria",
        "vale cada centavo pago",
        "a mensalidade aumentou demais este ano",
        "os planos são acessíveis e justos",
        "falta uma opção de plano mais barato",
        "o valor cobrado é um absurdo",
    ],
    "plataforma": [
        "o aplicativo trava o tempo todo",
        "o site é lento e dá erro ao entrar",
        "a plataforma é fácil de usar e intuitiva",
        "não consigo fazer login há dias",
        "o sistema vive fora do ar",
        "o app precisa de uma atualização urgente",
        "a navegação do portal é confusa",
        "adorei o novo layout da plataforma",
        "o vídeo não carrega no celular",
        "a plataforma é estável e rápida",
        "o sistema perdeu meus dados de acesso",
        "o aplicativo é bem organizado e funcional",
    ],
    "conteudo": [
        "o conteúdo das aulas é muito bom",
        "o material didático está desatualizado",
        "os professores explicam muito bem",
        "faltam exemplos práticos nas aulas",
        "o conteúdo é raso e repetitivo",
        "gostei muito da qualidade do material",
        "as aulas são claras e bem organizadas",
        "o curso não atendeu minhas expectativas",
        "os exercícios ajudam bastante no aprendizado",
        "o conteúdo poderia ser mais aprofundado",
        "os professores são excelentes",
        "as aulas gravadas têm áudio ruim",
    ],
    "cobranca": [
        "fui cobrado duas vezes no mesmo mês",
        "o boleto veio com valor errado",
        "tive dificuldade para cancelar a assinatura",
        "o estorno ainda não foi feito",
        "a fatura chegou depois do vencimento",
        "cobraram uma taxa que ninguém me explicou",
        "o cancelamento foi simples e rápido",
        "recebi cobrança de um serviço que cancelei",
        "o pagamento no cartão foi recusado sem motivo",
        "a emissão da segunda via do boleto é complicada",
        "o reembolso demorou mais de um mês",
        "a cobrança é transparente e sem surpresas",
    ],
    "prazos": [
        "o prazo de entrega do certificado foi estourado",
        "o documento chegou muito antes do previsto",
        "a liberação do acesso demorou semanas",
        "tudo foi entregue dentro do prazo combinado",
        "esperei meses pelo meu diploma",
        "a matrícula foi processada rapidamente",
        "o prazo informado nunca é cumprido",
        "recebi o material no dia seguinte",
        "a secretaria demora muito para emitir declarações",
        "o processo de rematrícula foi ágil",
        "atrasaram a entrega do meu cadastro",
        "o resultado saiu antes do esperado",
    ],
    "estrutura": [
        "as salas são limpas e confortáveis",
        "o laboratório está sempre quebrado",
        "falta estacionamento no campus",
        "a biblioteca tem um ótimo acervo",
        "o ar-condicionado das salas não funciona",
        "o espaço físico é bem cuidado",
        "o wi-fi do campus é péssimo",
        "os banheiros estão sempre sujos",
        "a cantina tem boas opções",
        "a estrutura do polo é moderna",
        "faltam tomadas nas salas de aula",
        "o prédio é de fácil acesso",
    ],
}

OPENERS = ["", "", "", "olha, ", "sinceramente, ", "na minha opinião ", "acho que ", "para mim ", "gente, "]
CLOSERS = ["", "", "", ".", "!", " mesmo.", ", só isso.", ", é o que tenho a dizer.", " no geral."]
VAGUE = ["ok", "tudo bem", "sem comentários", "nada a declarar", "normal", "razoável", "não sei dizer", "como sempre", "pode melhorar", "nota 10", "tanto faz", "bom"]


def _typo(text: str, rng: random.Random, p: float = 0.03) -> str:
    chars = list(text)
    for i in range(len(chars) - 1):
        if chars[i].isalpha() and rng.random() < p:
            op = rng.random()
            if op < 0.4:
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
            elif op < 0.7:
                chars[i] = ""
            else:
                chars[i] = chars[i] * 2
    return "".join(chars)


def _single(cat: str, rng: random.Random) -> str:
    return rng.choice(OPENERS) + rng.choice(CATEGORIES[cat]) + rng.choice(CLOSERS)


def generate(n: int = 20000, seed: int = 42, vague_rate: float = 0.08, mixed_rate: float = 0.12) -> pd.DataFrame:
    """Return a DataFrame with columns ``comment`` and ``category``."""
    rng = random.Random(seed)
    cats = list(CATEGORIES)
    rows = []
    for _ in range(n):
        r = rng.random()
        if r < vague_rate:
            text, label = rng.choice(VAGUE), rng.choice(cats)
        elif r < vague_rate + mixed_rate:
            main, other = rng.sample(cats, 2)
            text = f"{_single(main, rng)} e {rng.choice(CATEGORIES[other])}"
            label = main
        else:
            label = rng.choice(cats)
            text = _single(label, rng)
        if rng.random() < 0.35:
            text = _typo(text, rng)
        rows.append((text.strip(), label))
    return pd.DataFrame(rows, columns=["comment", "category"])
