package main

import (
	"encoding/json"
	"math"
	"os"
	"sort"
)

// VectorStore — JSON-хранилище с brute-force cosine search.
type VectorStore struct {
	Chunks []Chunk `json:"chunks"`
}

// NewVectorStore создаёт пустое хранилище.
func NewVectorStore() *VectorStore {
	return &VectorStore{}
}

// Add добавляет чанки в хранилище.
func (s *VectorStore) Add(chunks []Chunk) {
	s.Chunks = append(s.Chunks, chunks...)
}

// Search находит top-K ближайших чанков по cosine similarity.
func (s *VectorStore) Search(query []float32, topK int) []SearchResult {
	results := make([]SearchResult, 0, len(s.Chunks))
	for _, chunk := range s.Chunks {
		if len(chunk.Embedding) == 0 {
			continue
		}
		score := cosineSimilarity(query, chunk.Embedding)
		results = append(results, SearchResult{Chunk: chunk, Score: score})
	}

	sort.Slice(results, func(i, j int) bool {
		return results[i].Score > results[j].Score
	})

	if topK > len(results) {
		topK = len(results)
	}
	return results[:topK]
}

// Save сохраняет хранилище в JSON-файл.
func (s *VectorStore) Save(path string) error {
	data, err := json.Marshal(s)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

// Load загружает хранилище из JSON-файла.
func (s *VectorStore) Load(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, s)
}

// Stats возвращает статистику хранилища.
func (s *VectorStore) Stats() StoreStats {
	stats := StoreStats{
		TotalChunks: len(s.Chunks),
		BySources:   make(map[string]int),
	}
	if len(s.Chunks) == 0 {
		return stats
	}

	sizes := make([]int, len(s.Chunks))
	total := 0
	stats.MinSize = math.MaxInt
	for i, chunk := range s.Chunks {
		size := chunk.Metadata.CharCount
		sizes[i] = size
		total += size
		if size < stats.MinSize {
			stats.MinSize = size
		}
		if size > stats.MaxSize {
			stats.MaxSize = size
		}
		stats.BySources[chunk.Metadata.Source]++
	}
	stats.AvgSize = float64(total) / float64(len(s.Chunks))

	sort.Ints(sizes)
	mid := len(sizes) / 2
	if len(sizes)%2 == 0 {
		stats.MedianSize = (sizes[mid-1] + sizes[mid]) / 2
	} else {
		stats.MedianSize = sizes[mid]
	}

	return stats
}

// cosineSimilarity вычисляет косинусное сходство двух векторов.
func cosineSimilarity(a, b []float32) float32 {
	var dot, normA, normB float32
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (sqrt32(normA) * sqrt32(normB))
}

func sqrt32(x float32) float32 {
	return float32(math.Sqrt(float64(x)))
}
