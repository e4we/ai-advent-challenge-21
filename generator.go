package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Generator — HTTP-клиент для Ollama /api/generate.
type Generator struct {
	BaseURL string
	Model   string
}

// NewGenerator создаёт новый Generator.
func NewGenerator(baseURL, model string) *Generator {
	return &Generator{BaseURL: baseURL, Model: model}
}

type generateRequest struct {
	Model   string            `json:"model"`
	Prompt  string            `json:"prompt"`
	Stream  bool              `json:"stream"`
	Options map[string]any    `json:"options"`
}

type generateResponse struct {
	Response string `json:"response"`
}

// Generate генерирует ответ на вопрос с контекстом.
func (g *Generator) Generate(ctx context.Context, question string, results []SearchResult) (string, error) {
	prompt := buildPrompt(question, results)

	reqBody, _ := json.Marshal(generateRequest{
		Model:  g.Model,
		Prompt: prompt,
		Stream: false,
		Options: map[string]any{
			"temperature": 0.3,
			"num_predict": 1024,
		},
	})

	ctx, cancel := context.WithTimeout(ctx, 120*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, "POST", g.BaseURL+"/api/generate", bytes.NewReader(reqBody))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("не удалось подключиться к Ollama: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("Ollama вернул %d: %s", resp.StatusCode, string(body))
	}

	var result generateResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return "", err
	}
	return result.Response, nil
}

func buildPrompt(question string, results []SearchResult) string {
	var sb strings.Builder
	sb.WriteString("Ты — полезный ассистент. Ответь на вопрос, используя ТОЛЬКО предоставленный контекст.\n")
	sb.WriteString("Если в контексте нет достаточной информации, скажи об этом.\n")
	sb.WriteString("Отвечай на русском языке. Будь точным и конкретным.\n")
	sb.WriteString("Указывай источники (файл и раздел) для каждого утверждения.\n")
	sb.WriteString("\nКОНТЕКСТ:\n")

	for i, r := range results {
		if i > 0 {
			sb.WriteString("---\n")
		}
		fmt.Fprintf(&sb, "[Источник: %s, Раздел: %s]\n", r.Chunk.Metadata.Source, r.Chunk.Metadata.Section)
		sb.WriteString(r.Chunk.Text)
		sb.WriteString("\n")
	}

	fmt.Fprintf(&sb, "\nВОПРОС: %s\n", question)
	return sb.String()
}
