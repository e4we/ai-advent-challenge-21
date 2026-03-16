package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestCosineSimilarity_Identical(t *testing.T) {
	v := []float32{1, 2, 3, 4, 5}
	score := cosineSimilarity(v, v)
	if math.Abs(float64(score)-1.0) > 0.001 {
		t.Errorf("cosine(v, v) = %f, ожидалось ≈ 1.0", score)
	}
}

func TestCosineSimilarity_Orthogonal(t *testing.T) {
	a := []float32{1, 0}
	b := []float32{0, 1}
	score := cosineSimilarity(a, b)
	if math.Abs(float64(score)) > 0.001 {
		t.Errorf("cosine([1,0], [0,1]) = %f, ожидалось ≈ 0.0", score)
	}
}

func TestCosineSimilarity_Opposite(t *testing.T) {
	a := []float32{1, 0}
	b := []float32{-1, 0}
	score := cosineSimilarity(a, b)
	if math.Abs(float64(score)+1.0) > 0.001 {
		t.Errorf("cosine([1,0], [-1,0]) = %f, ожидалось ≈ -1.0", score)
	}
}

func TestVectorStore_SearchOrder(t *testing.T) {
	store := NewVectorStore()
	store.Add([]Chunk{
		{Text: "close", Embedding: []float32{0.9, 0.1, 0.0}, Metadata: ChunkMetadata{ChunkID: "a"}},
		{Text: "medium", Embedding: []float32{0.5, 0.5, 0.0}, Metadata: ChunkMetadata{ChunkID: "b"}},
		{Text: "far", Embedding: []float32{0.0, 0.1, 0.9}, Metadata: ChunkMetadata{ChunkID: "c"}},
	})

	results := store.Search([]float32{1.0, 0.0, 0.0}, 3)
	if len(results) != 3 {
		t.Fatalf("ожидалось 3 результата, получено %d", len(results))
	}
	if results[0].Chunk.Text != "close" {
		t.Errorf("первый результат = %q, ожидалось 'close'", results[0].Chunk.Text)
	}
	if results[0].Score <= results[1].Score {
		t.Error("результаты не отсортированы по убыванию score")
	}
}

func TestVectorStore_SaveLoad(t *testing.T) {
	store := NewVectorStore()
	store.Add([]Chunk{
		{
			Text:      "test chunk",
			Embedding: []float32{0.1, 0.2, 0.3},
			Metadata:  ChunkMetadata{Source: "test.md", ChunkID: "abc123"},
		},
	})

	tmpDir := t.TempDir()
	path := filepath.Join(tmpDir, "test_index.json")

	if err := store.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}

	loaded := NewVectorStore()
	if err := loaded.Load(path); err != nil {
		t.Fatalf("Load: %v", err)
	}

	if len(loaded.Chunks) != 1 {
		t.Fatalf("загружено %d чанков, ожидалось 1", len(loaded.Chunks))
	}
	if loaded.Chunks[0].Text != "test chunk" {
		t.Errorf("текст = %q, ожидалось 'test chunk'", loaded.Chunks[0].Text)
	}
	if loaded.Chunks[0].Metadata.Source != "test.md" {
		t.Errorf("source = %q, ожидалось 'test.md'", loaded.Chunks[0].Metadata.Source)
	}

	// Проверка файла создан
	if _, err := os.Stat(path); os.IsNotExist(err) {
		t.Error("файл индекса не создан")
	}
}

func TestVectorStore_TopK(t *testing.T) {
	store := NewVectorStore()
	for i := 0; i < 10; i++ {
		emb := make([]float32, 3)
		emb[i%3] = float32(i)
		store.Add([]Chunk{
			{Text: "chunk", Embedding: emb, Metadata: ChunkMetadata{ChunkID: "x"}},
		})
	}

	results := store.Search([]float32{1, 0, 0}, 3)
	if len(results) != 3 {
		t.Errorf("ожидалось 3 результата, получено %d", len(results))
	}
}
