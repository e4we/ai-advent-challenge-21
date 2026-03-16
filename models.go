package main

// ChunkMetadata — метаданные чанка.
type ChunkMetadata struct {
	Source     string `json:"source"`
	Title      string `json:"title"`
	Section    string `json:"section"`
	ChunkID    string `json:"chunk_id"`
	Strategy   string `json:"strategy"`
	CharCount  int    `json:"char_count"`
	ChunkIndex int    `json:"chunk_index"`
}

// Chunk — фрагмент текста с эмбеддингом и метаданными.
type Chunk struct {
	Text      string        `json:"text"`
	Metadata  ChunkMetadata `json:"metadata"`
	Embedding []float32     `json:"embedding"`
}

// SearchResult — результат поиска.
type SearchResult struct {
	Chunk Chunk   `json:"chunk"`
	Score float32 `json:"score"`
}

// Document — загруженный документ.
type Document struct {
	Source string
	Text   string
}

// StoreStats — статистика хранилища.
type StoreStats struct {
	TotalChunks int
	MinSize     int
	MaxSize     int
	AvgSize     float64
	MedianSize  int
	BySources   map[string]int
}
