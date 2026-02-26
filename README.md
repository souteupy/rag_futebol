# RAG Simples (Sem API / Sem LLM Externa)

Este projeto é uma introdução prática a **RAG (Retrieval-Augmented Generation)** usando Python, com um exemplo 100% local.

Objetivo: mostrar como montar um fluxo de **busca semântica + resposta** sem depender de API externa, para fins de estudo e experimentação.

## O que este projeto faz

Este RAG simples:

- cria uma pequena base de conhecimento (Q&A) sobre um time fictício;
- transforma os textos em vetores (embeddings);
- indexa esses vetores com **FAISS**;
- recebe uma pergunta do usuário;
- busca os itens mais parecidos semanticamente;
- retorna a resposta do item mais similar (com score).

Importante: neste primeiro passo, a "geração" da resposta é enxuta (retorna a melhor resposta recuperada). Depois, você pode conectar uma LLM no `generate_answer()`.

## Conceito rápido (para estudantes)

RAG normalmente tem 2 etapas:

1. **Retrieval (Recuperação)**: encontrar, em uma base, os trechos mais relevantes para a pergunta.
2. **Generation (Geração)**: usar esses trechos como contexto para uma LLM gerar a resposta final.

Neste projeto, vamos implementar primeiro a parte essencial:

- **Retrieval semântico** (com embeddings + FAISS)
- e uma resposta simples baseada no melhor resultado encontrado.

Isso já permite entender o coração do RAG antes de adicionar uma LLM.

## Tecnologias usadas

- `sentence-transformers` (gera embeddings)
- `faiss-cpu` (busca vetorial rápida)
- `numpy` (manipulação numérica)

## Instalação

Instale as dependências:

```bash
pip install sentence-transformers faiss-cpu numpy
```

Exemplos de perguntas para testar:

- `Qual é o estádio e quantas pessoas cabem?`
- `Quem é o técnico?`
- `Qual é o clássico do time?`
- `Qual foi o maior título?`

## O que observar nos testes

Ao fazer uma pergunta, o programa mostra:

- a **resposta final** (vinda do item mais similar);
- os **Top-3 matches** com score de similaridade.

Isso ajuda a entender se o mecanismo de recuperação está funcionando bem.

Se uma pergunta vier muito diferente da base, o score pode cair e o sistema retorna uma mensagem dizendo que não encontrou a informação.

## Explicando o fluxo do código (passo a passo)

### 1) Base Q&A

A lista `QA` representa uma base de conhecimento pequena, com perguntas e respostas.

### 2) Preparação dos documentos

A função `build_docs()` transforma cada Q&A em um documento com:

- `id`
- `q`
- `a`
- `text` (texto combinado em formato `Q: ... A: ...`)

Esse `text` é o que será vetorizado.

### 3) Embeddings + índice vetorial

Em `build_index()`:

- o modelo `SentenceTransformer` gera embeddings;
- os embeddings são normalizados;
- o `FAISS` cria um índice (`IndexFlatIP`) para busca por similaridade.

Como os vetores estão normalizados, o produto interno (`IP`) funciona como aproximação de similaridade cosseno.

### 4) Recuperação (retrieve)

Quando o usuário pergunta algo:

- a pergunta é normalizada;
- vira embedding;
- o FAISS busca os `k` itens mais similares;
- retornamos os hits com `score` e documento correspondente.

### 5) Resposta (generate_answer)

Neste projeto, a função `generate_answer()` é propositalmente simples:

- pega o hit com maior score;
- se o score for baixo, responde que não encontrou;
- senão, retorna a resposta daquele documento.

Isso é suficiente para validar a etapa de retrieval antes de adicionar uma LLM.

## Limitações (importantes para aprender)

Este projeto é ótimo para estudo, mas é um RAG simplificado:

- a base é pequena e fixa (lista em memória);
- não há chunking de documentos longos;
- não há reranking;
- não há LLM gerando resposta contextualizada;
- não há persistência do índice em disco.

Esses pontos são evoluções naturais para as próximas etapas.

## Próximos passos sugeridos

- Ler dados de arquivo (`.txt`, `.csv`, `.json`)
- Persistir índice FAISS em disco
- Ajustar `min_score`
- Melhorar o texto indexado (somente resposta, pergunta+resposta, metadados)
- Adicionar logs para entender recuperação

## Desafio (próxima etapa)

No final, o próximo desafio é:

**jogar o retorno dos vetores (Top-k recuperado) para uma LLM** e pedir para ela gerar uma resposta final usando esse contexto.

Exemplo de ideia de fluxo:

1. usuário faz a pergunta
2. FAISS retorna Top-3 documentos mais similares
3. você monta um `contexto` com esses documentos
4. envia `pergunta + contexto` para a LLM
5. a LLM responde com base no material recuperado

Quando vocês implementarem isso, terão um RAG mais próximo do padrão usado em aplicações reais.

