# RAG Mini

Минимальный RAG-пайплайн на чистом Go (stdlib only + Ollama).

## Требования

- Go 1.22+
- [Ollama](https://ollama.com/) с моделями:
  - `nomic-embed-text` — для эмбеддингов
  - `llama3.2` — для генерации ответов (команда `ask`)

## Установка

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Использование

Положите `.md` или `.txt` документы в директорию `documents/`, затем:

```bash
# Индексация документов
make run-index

# Поиск по индексу
make run-search Q="ваш запрос"

# Сравнение стратегий чанкинга
make run-compare

# Вопрос-ответ (RAG)
make run-ask Q="ваш вопрос"

# Информация об индексах
make run-info
```

## Конфигурация

| Переменная | По умолчанию | Описание |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | URL Ollama |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Модель эмбеддингов |
| `LLM_MODEL` | `llama3.2` | Модель генерации |
| `DOCUMENTS_DIR` | `./documents` | Директория с документами |
| `INDEXES_DIR` | `./indexes` | Директория для индексов |

## Тесты

```bash
go test -v ./...
```

Тесты не требуют Ollama.
