package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

func envOrDefault(key, defaultVal string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return defaultVal
}

func envOrDefaultInt(key string, defaultVal int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return defaultVal
}

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	ollamaURL := envOrDefault("OLLAMA_BASE_URL", "http://localhost:11434")
	embModel := envOrDefault("EMBEDDING_MODEL", "nomic-embed-text")
	llmModel := envOrDefault("LLM_MODEL", "llama3.2")
	docsDir := envOrDefault("DOCUMENTS_DIR", "./documents")
	indexesDir := envOrDefault("INDEXES_DIR", "./indexes")
	fixedSize := envOrDefaultInt("FIXED_CHUNK_SIZE", 500)
	fixedOverlap := envOrDefaultInt("FIXED_CHUNK_OVERLAP", 75)
	structMax := envOrDefaultInt("STRUCT_MAX_CHUNK_SIZE", 500)
	concurrency := envOrDefaultInt("EMBED_CONCURRENCY", 5)

	ctx := context.Background()

	switch os.Args[1] {
	case "index":
		cmdIndex(ctx, docsDir, indexesDir, ollamaURL, embModel, fixedSize, fixedOverlap, structMax, concurrency)
	case "search":
		query := getQuery()
		cmdSearch(ctx, query, indexesDir, ollamaURL, embModel)
	case "compare":
		cmdCompare(ctx, indexesDir, ollamaURL, embModel)
	case "ask":
		question := getQuery()
		cmdAsk(ctx, question, indexesDir, ollamaURL, embModel, llmModel)
	case "info":
		cmdInfo(indexesDir)
	default:
		printUsage()
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println(`Usage:
  rag index              Индексация документов (обе стратегии)
  rag search "запрос"    Поиск по обоим индексам (top-3)
  rag compare            Сравнение стратегий по тестовым запросам
  rag ask "вопрос"       Полный RAG: поиск + генерация ответа
  rag info               Информация об индексах`)
}

func getQuery() string {
	if len(os.Args) < 3 {
		fmt.Fprintf(os.Stderr, "Укажите запрос: rag %s \"ваш запрос\"\n", os.Args[1])
		os.Exit(1)
	}
	return strings.Join(os.Args[2:], " ")
}

func loadDocuments(dir string) []Document {
	entries, err := os.ReadDir(dir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка чтения директории %s: %v\n", dir, err)
		fmt.Fprintf(os.Stderr, "Положите .md или .txt файлы в %s\n", dir)
		os.Exit(1)
	}

	var docs []Document
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(entry.Name()))
		if ext != ".md" && ext != ".txt" {
			continue
		}
		content, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			fmt.Fprintf(os.Stderr, "Ошибка чтения файла %s: %v\n", entry.Name(), err)
			continue
		}
		docs = append(docs, Document{Source: entry.Name(), Text: string(content)})
	}

	if len(docs) == 0 {
		fmt.Fprintf(os.Stderr, "Нет документов в %s\n", dir)
		fmt.Fprintf(os.Stderr, "Положите .md или .txt файлы в %s\n", dir)
		os.Exit(1)
	}
	return docs
}

func cmdIndex(ctx context.Context, docsDir, indexesDir, ollamaURL, embModel string, fixedSize, fixedOverlap, structMax, concurrency int) {
	docs := loadDocuments(docsDir)

	totalChars := 0
	for _, d := range docs {
		totalChars += len([]rune(d.Text))
	}
	pages := totalChars / 2000
	fmt.Printf("Загружено %d документов, ~%d символов (~%d страниц)\n\n", len(docs), totalChars, pages)

	// Fixed chunking
	fixed := &FixedChunker{ChunkSize: fixedSize, Overlap: fixedOverlap}
	var fixedChunks []Chunk
	fmt.Println("=== Fixed Chunker ===")
	for _, doc := range docs {
		chunks := fixed.Chunk(doc.Text, doc.Source)
		fmt.Printf("  %s: %d чанков\n", doc.Source, len(chunks))
		fixedChunks = append(fixedChunks, chunks...)
	}
	fmt.Printf("  Итого: %d чанков\n\n", len(fixedChunks))

	// Structural chunking
	structural := &StructuralChunker{MaxChunkSize: structMax}
	var structChunks []Chunk
	fmt.Println("=== Structural Chunker ===")
	for _, doc := range docs {
		chunks := structural.Chunk(doc.Text, doc.Source)
		fmt.Printf("  %s: %d чанков\n", doc.Source, len(chunks))
		structChunks = append(structChunks, chunks...)
	}
	fmt.Printf("  Итого: %d чанков\n\n", len(structChunks))

	// Embeddings
	embedder := NewEmbedder(ollamaURL, embModel)

	fmt.Println("Генерация эмбеддингов (fixed)...")
	fixedTexts := make([]string, len(fixedChunks))
	for i, c := range fixedChunks {
		fixedTexts[i] = c.Text
	}
	startFixed := time.Now()
	fixedEmbs, err := embedder.EmbedBatch(ctx, fixedTexts, concurrency)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка Ollama: %v\n", err)
		fmt.Fprintf(os.Stderr, "Убедитесь что Ollama запущен: ollama serve\n")
		fmt.Fprintf(os.Stderr, "И модель загружена: ollama pull %s\n", embModel)
		os.Exit(1)
	}
	fixedDur := time.Since(startFixed)
	for i := range fixedChunks {
		fixedChunks[i].Embedding = fixedEmbs[i]
	}

	fmt.Println("\nГенерация эмбеддингов (structural)...")
	structTexts := make([]string, len(structChunks))
	for i, c := range structChunks {
		structTexts[i] = c.Text
	}
	startStruct := time.Now()
	structEmbs, err := embedder.EmbedBatch(ctx, structTexts, concurrency)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка Ollama: %v\n", err)
		fmt.Fprintf(os.Stderr, "Убедитесь что Ollama запущен: ollama serve\n")
		fmt.Fprintf(os.Stderr, "И модель загружена: ollama pull %s\n", embModel)
		os.Exit(1)
	}
	structDur := time.Since(startStruct)
	for i := range structChunks {
		structChunks[i].Embedding = structEmbs[i]
	}

	// Save
	if err := os.MkdirAll(indexesDir, 0755); err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка создания директории %s: %v\n", indexesDir, err)
		os.Exit(1)
	}

	fixedStore := NewVectorStore()
	fixedStore.Add(fixedChunks)
	if err := fixedStore.Save(filepath.Join(indexesDir, "index_fixed.json")); err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка сохранения индекса: %v\n", err)
		os.Exit(1)
	}

	structStore := NewVectorStore()
	structStore.Add(structChunks)
	if err := structStore.Save(filepath.Join(indexesDir, "index_structural.json")); err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка сохранения индекса: %v\n", err)
		os.Exit(1)
	}

	// Stats
	fmt.Println("\n════════════════════════════════════════")
	fmt.Println("  СТАТИСТИКА")
	fmt.Println("════════════════════════════════════════")
	printStats("Fixed", fixedStore.Stats(), fixedDur)
	printStats("Structural", structStore.Stats(), structDur)
}

func printStats(name string, stats StoreStats, dur time.Duration) {
	fmt.Printf("\n  --- %s ---\n", name)
	fmt.Printf("  Чанков:        %d\n", stats.TotalChunks)
	fmt.Printf("  Мин. размер:   %d\n", stats.MinSize)
	fmt.Printf("  Макс. размер:  %d\n", stats.MaxSize)
	fmt.Printf("  Средний:       %.0f\n", stats.AvgSize)
	fmt.Printf("  Медиана:       %d\n", stats.MedianSize)
	fmt.Printf("  Время эмбед.:  %s\n", dur.Round(time.Millisecond))
	fmt.Printf("  По источникам:\n")
	for src, count := range stats.BySources {
		fmt.Printf("    %s: %d\n", src, count)
	}
}

func cmdSearch(ctx context.Context, query, indexesDir, ollamaURL, embModel string) {
	embedder := NewEmbedder(ollamaURL, embModel)

	fmt.Printf("🔍 Запрос: \"%s\"\n", query)

	queryEmb, err := embedder.Embed(ctx, query)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка Ollama: %v\n", err)
		fmt.Fprintf(os.Stderr, "Убедитесь что Ollama запущен: ollama serve\n")
		fmt.Fprintf(os.Stderr, "И модель загружена: ollama pull %s\n", embModel)
		os.Exit(1)
	}

	for _, indexName := range []string{"index_fixed", "index_structural"} {
		store := NewVectorStore()
		path := filepath.Join(indexesDir, indexName+".json")
		if err := store.Load(path); err != nil {
			fmt.Fprintf(os.Stderr, "Ошибка загрузки %s: %v\n", path, err)
			fmt.Fprintf(os.Stderr, "Сначала запустите: rag index\n")
			os.Exit(1)
		}

		results := store.Search(queryEmb, 3)
		fmt.Printf("\n=== %s ===\n", indexName)
		for i, r := range results {
			preview := truncate(r.Chunk.Text, 80)
			fmt.Printf("  #%d [%.4f] %s → %s\n", i+1, r.Score, r.Chunk.Metadata.Source, r.Chunk.Metadata.Section)
			fmt.Printf("     %s\n", preview)
		}
	}
}

func cmdCompare(ctx context.Context, indexesDir, ollamaURL, embModel string) {
	var testQueries = []string{
		"Что такое декораторы в Python?",
		"Как работает обучение с подкреплением?",
		"Объясни архитектуру трансформера",
		"Как выбрать стратегию chunking для RAG?",
		"Что такое теорема CAP?",
		"Какие есть метрики оценки моделей машинного обучения?",
		"Как работает кэширование в распределённых системах?",
		"Что такое Circuit Breaker?",
	}

	embedder := NewEmbedder(ollamaURL, embModel)

	fixedStore := NewVectorStore()
	if err := fixedStore.Load(filepath.Join(indexesDir, "index_fixed.json")); err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка загрузки индекса: %v\n", err)
		fmt.Fprintf(os.Stderr, "Сначала запустите: rag index\n")
		os.Exit(1)
	}

	structStore := NewVectorStore()
	if err := structStore.Load(filepath.Join(indexesDir, "index_structural.json")); err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка загрузки индекса: %v\n", err)
		fmt.Fprintf(os.Stderr, "Сначала запустите: rag index\n")
		os.Exit(1)
	}

	var fixedWins, structWins int
	var totalFixedScore, totalStructScore float32

	for _, q := range testQueries {
		queryEmb, err := embedder.Embed(ctx, q)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Ошибка Ollama: %v\n", err)
			fmt.Fprintf(os.Stderr, "Убедитесь что Ollama запущен: ollama serve\n")
			fmt.Fprintf(os.Stderr, "И модель загружена: ollama pull %s\n", embModel)
			os.Exit(1)
		}

		fixedResults := fixedStore.Search(queryEmb, 3)
		structResults := structStore.Search(queryEmb, 3)

		fixedAvgScore := avgScore(fixedResults)
		structAvgScore := avgScore(structResults)
		fixedAvgLen := avgLen(fixedResults)
		structAvgLen := avgLen(structResults)

		totalFixedScore += fixedAvgScore
		totalStructScore += structAvgScore

		winner := "🏗️ Structural"
		if fixedAvgScore > structAvgScore {
			winner = "📏 Fixed"
			fixedWins++
		} else {
			structWins++
		}

		fmt.Printf("❓ %s\n", q)
		fmt.Printf("   Fixed:      avg_score=%.4f  avg_len=%d\n", fixedAvgScore, fixedAvgLen)
		fmt.Printf("   Structural: avg_score=%.4f  avg_len=%d\n", structAvgScore, structAvgLen)
		fmt.Printf("   Победитель: %s\n\n", winner)
	}

	n := float32(len(testQueries))
	fmt.Println("════════════════════════════════════════")
	fmt.Println("  ИТОГО")
	fmt.Println("════════════════════════════════════════")
	fmt.Printf("  Запросов:                %d\n", len(testQueries))
	fmt.Printf("  Побед Fixed:             %d\n", fixedWins)
	fmt.Printf("  Побед Structural:        %d\n", structWins)
	fmt.Printf("  Средний score Fixed:     %.4f\n", totalFixedScore/n)
	fmt.Printf("  Средний score Structural: %.4f\n", totalStructScore/n)
}

func cmdAsk(ctx context.Context, question, indexesDir, ollamaURL, embModel, llmModel string) {
	embedder := NewEmbedder(ollamaURL, embModel)
	generator := NewGenerator(ollamaURL, llmModel)

	store := NewVectorStore()
	if err := store.Load(filepath.Join(indexesDir, "index_structural.json")); err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка загрузки индекса: %v\n", err)
		fmt.Fprintf(os.Stderr, "Сначала запустите: rag index\n")
		os.Exit(1)
	}

	queryEmb, err := embedder.Embed(ctx, question)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка Ollama: %v\n", err)
		fmt.Fprintf(os.Stderr, "Убедитесь что Ollama запущен: ollama serve\n")
		fmt.Fprintf(os.Stderr, "И модель загружена: ollama pull %s\n", embModel)
		os.Exit(1)
	}

	results := store.Search(queryEmb, 5)

	fmt.Printf("📚 Контекст (%d чанков):\n", len(results))
	for i, r := range results {
		fmt.Printf("  #%d [%.2f] %s → %s\n", i+1, r.Score, r.Chunk.Metadata.Source, r.Chunk.Metadata.Section)
	}

	fmt.Println("\nГенерация ответа...")
	answer, err := generator.Generate(ctx, question, results)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Ошибка Ollama: %v\n", err)
		fmt.Fprintf(os.Stderr, "Убедитесь что Ollama запущен: ollama serve\n")
		fmt.Fprintf(os.Stderr, "И модель загружена: ollama pull %s\n", llmModel)
		os.Exit(1)
	}

	fmt.Println("────────────────────────────────────")
	fmt.Println(answer)
	fmt.Println("────────────────────────────────────")
}

func cmdInfo(indexesDir string) {
	for _, indexName := range []string{"index_fixed", "index_structural"} {
		path := filepath.Join(indexesDir, indexName+".json")
		info, err := os.Stat(path)
		if err != nil {
			fmt.Printf("=== %s === (не найден)\n\n", indexName)
			continue
		}

		store := NewVectorStore()
		if err := store.Load(path); err != nil {
			fmt.Printf("=== %s === (ошибка загрузки: %v)\n\n", indexName, err)
			continue
		}

		stats := store.Stats()
		embDim := 0
		if len(store.Chunks) > 0 {
			embDim = len(store.Chunks[0].Embedding)
		}

		sections := make(map[string]bool)
		for _, c := range store.Chunks {
			sections[c.Metadata.Section] = true
		}

		fmt.Printf("=== %s ===\n", indexName)
		fmt.Printf("  Размер файла:    %.1f KB\n", float64(info.Size())/1024)
		fmt.Printf("  Чанков:          %d\n", stats.TotalChunks)
		fmt.Printf("  Размерность:     %d\n", embDim)
		fmt.Printf("  Уникальных секций: %d\n", len(sections))
		fmt.Printf("  По источникам:\n")
		for src, count := range stats.BySources {
			fmt.Printf("    %s: %d\n", src, count)
		}
		fmt.Println()
	}
}

func truncate(s string, maxLen int) string {
	runes := []rune(s)
	// Убрать переносы строк
	for i, r := range runes {
		if r == '\n' {
			runes[i] = ' '
		}
	}
	if len(runes) > maxLen {
		return string(runes[:maxLen]) + "..."
	}
	return string(runes)
}

func avgScore(results []SearchResult) float32 {
	if len(results) == 0 {
		return 0
	}
	var sum float32
	for _, r := range results {
		sum += r.Score
	}
	return sum / float32(len(results))
}

func avgLen(results []SearchResult) int {
	if len(results) == 0 {
		return 0
	}
	total := 0
	for _, r := range results {
		total += r.Chunk.Metadata.CharCount
	}
	return total / len(results)
}
