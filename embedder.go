package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// Embedder — HTTP-клиент для Ollama /api/embeddings.
type Embedder struct {
	BaseURL string
	Model   string
}

// NewEmbedder создаёт новый Embedder.
func NewEmbedder(baseURL, model string) *Embedder {
	return &Embedder{BaseURL: baseURL, Model: model}
}

type embeddingRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
}

type embeddingResponse struct {
	Embedding []float32 `json:"embedding"`
}

// Embed получает эмбеддинг одного текста.
func (e *Embedder) Embed(ctx context.Context, text string) ([]float32, error) {
	// Обрезаем текст до 2000 символов, чтобы не превысить контекст модели
	runes := []rune(text)
	if len(runes) > 2000 {
		runes = runes[:2000]
		text = string(runes)
	}
	reqBody, _ := json.Marshal(embeddingRequest{Model: e.Model, Prompt: text})

	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, "POST", e.BaseURL+"/api/embeddings", bytes.NewReader(reqBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("не удалось подключиться к Ollama: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Ollama вернул %d: %s", resp.StatusCode, string(body))
	}

	var result embeddingResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, err
	}
	return result.Embedding, nil
}

type embedJob struct {
	index int
	text  string
}

// EmbedBatch получает эмбеддинги для списка текстов с пулом воркеров.
func (e *Embedder) EmbedBatch(ctx context.Context, texts []string, concurrency int) ([][]float32, error) {
	results := make([][]float32, len(texts))
	var counter atomic.Int64

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	jobs := make(chan embedJob, len(texts))
	var firstErr error
	var errOnce sync.Once
	var wg sync.WaitGroup

	for i := 0; i < concurrency; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for job := range jobs {
				if ctx.Err() != nil {
					return
				}
				emb, err := e.Embed(ctx, job.text)
				if err != nil {
					errOnce.Do(func() {
						firstErr = err
						cancel()
					})
					return
				}
				results[job.index] = emb

				count := counter.Add(1)
				total := int64(len(texts))
				if count%10 == 0 || count == total {
					suffix := ""
					if count == total {
						suffix = " done"
					}
					fmt.Fprintf(os.Stderr, "  Embedding %d/%d...%s\n", count, total, suffix)
				}
			}
		}()
	}

	for i, text := range texts {
		jobs <- embedJob{index: i, text: text}
	}
	close(jobs)

	wg.Wait()

	if firstErr != nil {
		return nil, firstErr
	}
	return results, nil
}
