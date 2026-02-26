import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# --- Base de conhecimento (10 QAs) ---
QA = [
    {
        "q": "Qual é o nome do time?",
        "a": "O time se chama Atlético Aurora, conhecido como 'Aurora'.",
    },
    {
        "q": "Qual é a cidade do Atlético Aurora?",
        "a": "O Atlético Aurora é de Nova Harmonia, uma cidade fictícia do sul do Brasil.",
    },
    {
        "q": "Qual é o estádio do Atlético Aurora e a capacidade?",
        "a": "O estádio é o Estádio Luar Central, com capacidade para 34.000 torcedores.",
    },
    {
        "q": "Quais são as cores do time?",
        "a": "As cores oficiais são azul-caneta e amarelo-ouro.",
    },
    {
        "q": "Qual é o apelido do time?",
        "a": "O apelido do Atlético Aurora é 'Serpentes do Luar'.",
    },
    {
        "q": "Quem é o técnico atual?",
        "a": "O técnico atual é Mauro Silveira, conhecido por pressionar alto e jogar em 4-3-3.",
    },
    {
        "q": "Qual é o estilo de jogo do Aurora?",
        "a": "O estilo é pressão alta, posse agressiva e transições rápidas pelos lados.",
    },
    {
        "q": "Quem é o artilheiro histórico do clube?",
        "a": "O artilheiro histórico é Caio Venturi, com 187 gols pelo Atlético Aurora.",
    },
    {
        "q": "Qual foi o maior título do clube?",
        "a": "O maior título foi a Copa do Vale (fictícia) conquistada em 2019.",
    },
    {
        "q": "Qual é a rivalidade principal do Atlético Aurora?",
        "a": "A rivalidade principal é contra o União Boreal, no clássico chamado 'Derby das Luzes'.",
    },
]


def normalize_text(s: str) -> str:
    return " ".join(str(s).strip().split())


def build_docs(qa_list):
    docs = []
    for i, item in enumerate(qa_list):
        q = normalize_text(item["q"])
        a = normalize_text(item["a"])
        docs.append({"id": i, "q": q, "a": a, "text": f"Q: {q}\nA: {a}"})
    return docs


def build_index(docs, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)

    texts = [d["text"] for d in docs]
    vecs = model.encode(texts, normalize_embeddings=True).astype(np.float32)

    index = faiss.IndexFlatIP(vecs.shape[1])  # cosine via embeddings normalizados
    index.add(vecs)

    return model, index


def retrieve(question: str, docs, model, index, k=3):
    q = normalize_text(question)
    q_vec = model.encode([q], normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(q_vec, k)

    hits = []
    for rank, doc_id in enumerate(ids[0]):
        hits.append({"score": float(scores[0][rank]), "doc": docs[int(doc_id)]})
    return hits


def generate_answer(user_question: str, hits, min_score=0.35) -> str:
    # RAG "enxuto": retorna a resposta do doc mais similar
    best = hits[0]
    if best["score"] < min_score:
        return 'Não encontrei isso na base (QA). Tente perguntar de outro jeito.'
    return best["doc"]["a"]


def main():
    docs = build_docs(QA)
    model, index = build_index(docs)

    print("RAG pronto. Pergunte algo sobre o Atlético Aurora. (digite 'sair' para encerrar)\n")

    while True:
        user_q = input("Pergunta> ").strip()
        if user_q.lower() in ("sair", "exit", "quit"):
            break

        hits = retrieve(user_q, docs, model, index, k=3)
        answer = generate_answer(user_q, hits)

        print("\nResposta:", answer)
        print("\nTop-3 matches:")
        for h in hits:
            print(f"- score={h['score']:.3f} | {h['doc']['q']}")
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()