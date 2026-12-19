/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package vectorstore

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

var (
	ErrVectorStoreFileNotFound = errors.New("vector store file not found")
	ErrIngestionQueueFull      = errors.New("ingestion queue is full")
	ErrPipelineNotRunning      = errors.New("ingestion pipeline is not running")
)

type jobControl struct {
	cancel     context.CancelFunc
	cancelled  bool
	done       chan struct{}
	publishing bool
}

func (ctrl *jobControl) stop() chan struct{} {
	ctrl.cancelled = true
	if ctrl.cancel != nil {
		ctrl.cancel()
	}
	return ctrl.done
}

// Embedder generates vector embeddings from text. Implementations
// wrap the actual embedding model (e.g. a model runtime deployment). Embed takes a
// context so a cancelled lifecycle or request aborts embedding work at
// the next checkpoint instead of running to completion.
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
	Dimension() int
}

// IngestionJob represents a file attachment job to be processed.
type IngestionJob struct {
	VectorStoreFileID string
	VectorStoreID     string
	FileID            string
	ChunkingStrategy  *ChunkingStrategy
}

// defaultStopTimeout bounds a Stop call from a shutdown path that does not
// supply its own deadline. It keeps process shutdown responsive even when a
// backend or embedder is wedged.
const defaultStopTimeout = 25 * time.Second

type lifecycleState uint8

const (
	stateStopped lifecycleState = iota
	stateRunning
	stateStopping
)

type pipelineGeneration struct {
	jobQueue   chan IngestionJob
	stopCh     chan struct{}
	rootCtx    context.Context
	rootCancel context.CancelFunc
	wg         sync.WaitGroup
	done       chan struct{}
}

// IngestionPipeline processes file attachment jobs asynchronously.
// It reads files, extracts text, chunks, embeds, and stores the
// resulting vectors in the backend.
type IngestionPipeline struct {
	backend      VectorStoreBackend
	fileStore    *FileStore
	manager      *Manager
	embedder     Embedder
	workers      int
	queueSize    int
	lifecycleMu  sync.Mutex
	mu           sync.RWMutex
	jobs         map[string]*jobControl
	fileStatuses map[string]*VectorStoreFile // vsf_id -> status
	state        lifecycleState
	generation   *pipelineGeneration
}

// PipelineConfig holds configuration for the ingestion pipeline.
type PipelineConfig struct {
	Workers   int // number of concurrent workers (default 2)
	QueueSize int // job queue buffer size (default 100)
}

// NewIngestionPipeline creates a new ingestion pipeline.
func NewIngestionPipeline(backend VectorStoreBackend, fileStore *FileStore, manager *Manager, embedder Embedder, cfg PipelineConfig) *IngestionPipeline {
	workers := cfg.Workers
	if workers <= 0 {
		workers = 2
	}
	queueSize := cfg.QueueSize
	if queueSize <= 0 {
		queueSize = 100
	}

	p := &IngestionPipeline{
		backend:      backend,
		fileStore:    fileStore,
		manager:      manager,
		embedder:     embedder,
		workers:      workers,
		queueSize:    queueSize,
		jobs:         make(map[string]*jobControl),
		fileStatuses: make(map[string]*VectorStoreFile),
		state:        stateStopped,
	}
	manager.registerLifecycleHooks(p.cancelStoreJobs, p.removeStoreFiles)
	return p
}

func (p *IngestionPipeline) cancelStoreJobs(ctx context.Context, id string) error {
	p.mu.Lock()
	var pending []chan struct{}
	for vsfID, ctrl := range p.jobs {
		if vsf := p.fileStatuses[vsfID]; vsf != nil && vsf.VectorStoreID == id {
			if done := ctrl.stop(); done != nil && !ctrl.publishing {
				pending = append(pending, done)
			}
		}
	}
	p.mu.Unlock()
	if len(pending) == 0 {
		return ctx.Err()
	}
	for _, done := range pending {
		select {
		case <-done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return nil
}

func (p *IngestionPipeline) removeStoreFiles(id string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for vsfID, vsf := range p.fileStatuses {
		if vsf.VectorStoreID == id {
			delete(p.fileStatuses, vsfID)
			delete(p.jobs, vsfID)
		}
	}
}

// Start launches the worker goroutines.
func (p *IngestionPipeline) Start() {
	for {
		p.lifecycleMu.Lock()
		p.mu.RLock()
		state := p.state
		var done chan struct{}
		if p.generation != nil {
			done = p.generation.done
		}
		p.mu.RUnlock()
		if state == stateRunning {
			p.lifecycleMu.Unlock()
			return
		}
		if state == stateStopping {
			p.lifecycleMu.Unlock()
			<-done
			continue
		}

		gen := &pipelineGeneration{
			jobQueue: make(chan IngestionJob, p.queueSize),
			stopCh:   make(chan struct{}),
			done:     make(chan struct{}),
		}
		gen.rootCtx, gen.rootCancel = context.WithCancel(context.Background())
		p.mu.Lock()
		p.generation = gen
		p.state = stateRunning
		p.mu.Unlock()
		for i := 0; i < p.workers; i++ {
			gen.wg.Add(1)
			go p.worker(gen)
		}
		go func() {
			gen.wg.Wait()
			close(gen.done)
			p.mu.Lock()
			if p.generation == gen && p.state == stateStopping {
				p.state = stateStopped
			}
			p.mu.Unlock()
		}()
		p.lifecycleMu.Unlock()
		return
	}
}

// Stop gracefully shuts down the pipeline, bounded by ctx.
//
// It stops accepting new jobs, fails any still queued, and waits for in-flight
// jobs to drain. If ctx is cancelled or its deadline elapses before draining
// completes, the pipeline root context is cancelled so in-flight jobs abort at
// their next checkpoint, and Stop returns ctx.Err() without blocking further.
// A nil ctx is treated as a bounded shutdown with defaultStopTimeout.
func (p *IngestionPipeline) Stop(ctx context.Context) error {
	p.lifecycleMu.Lock()
	if ctx == nil {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(context.Background(), defaultStopTimeout)
		defer cancel()
	}
	p.mu.Lock()
	state := p.state
	gen := p.generation
	if state == stateRunning {
		p.state = stateStopping
	}
	p.mu.Unlock()
	if state == stateStopped || gen == nil {
		p.lifecycleMu.Unlock()
		return nil
	}
	var queued []IngestionJob
	if state == stateRunning {
	drain:
		for {
			select {
			case job := <-gen.jobQueue:
				queued = append(queued, job)
			default:
				close(gen.stopCh)
				break drain
			}
		}
	}
	p.lifecycleMu.Unlock()
	// Persistence is best effort, as it was for individual job failures. The
	// in-memory status/count transition is applied for every drained job before
	// this bounded persistence attempt, so a registry error cannot leave jobs
	// stuck in progress or prevent the worker generation from shutting down.
	_ = p.failQueuedJobs(ctx, queued)
	if err := ctx.Err(); err != nil {
		gen.rootCancel()
		return err
	}

	select {
	case <-gen.done:
		gen.rootCancel()
		p.mu.Lock()
		if p.generation == gen {
			p.state = stateStopped
		}
		p.mu.Unlock()
		return nil
	case <-ctx.Done():
		gen.rootCancel()
		return ctx.Err()
	}
}

// AttachFile queues a file for processing and returns the VectorStoreFile status.
func (p *IngestionPipeline) AttachFile(vectorStoreID, fileID string, strategy *ChunkingStrategy) (*VectorStoreFile, error) {
	return p.AttachFileContext(context.Background(), vectorStoreID, fileID, strategy)
}

// AttachFileContext uses ctx for admission. Accepted jobs belong to the pipeline.
func (p *IngestionPipeline) AttachFileContext(ctx context.Context, vectorStoreID, fileID string, strategy *ChunkingStrategy) (*VectorStoreFile, error) {
	record, err := p.fileStore.Get(fileID)
	if err != nil {
		return nil, err
	}
	if record.Purpose == "vision" || !SupportsTextExtraction(record.Filename) {
		return nil, fmt.Errorf("%w: %s", ErrUnsupportedFileFormat, record.Filename)
	}
	if err := p.manager.CheckEmbeddingCompatibility(vectorStoreID); err != nil {
		return nil, err
	}

	p.lifecycleMu.Lock()
	defer p.lifecycleMu.Unlock()
	p.mu.RLock()
	gen := p.generation
	running := p.state == stateRunning
	p.mu.RUnlock()
	if !running || gen == nil {
		return nil, ErrPipelineNotRunning
	}
	if len(gen.jobQueue) >= cap(gen.jobQueue) {
		return nil, ErrIngestionQueueFull
	}

	p.manager.writeMu.Lock()
	defer p.manager.writeMu.Unlock()
	countCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if err := countCtx.Err(); err != nil {
		return nil, err
	}
	if err := p.manager.persistFileCountsLocked(countCtx, vectorStoreID, func(fc *FileCounts) {
		fc.InProgress++
		fc.Total++
	}); err != nil {
		return nil, err
	}

	vsfID := GenerateVectorStoreFileID()
	vsf := &VectorStoreFile{
		ID:               vsfID,
		Object:           "vector_store.file",
		VectorStoreID:    vectorStoreID,
		FileID:           fileID,
		Status:           "in_progress",
		ChunkingStrategy: cloneChunkingStrategy(strategy),
		CreatedAt:        time.Now().Unix(),
	}

	job := IngestionJob{
		VectorStoreFileID: vsfID,
		VectorStoreID:     vectorStoreID,
		FileID:            fileID,
		ChunkingStrategy:  vsf.ChunkingStrategy,
	}

	snapshot := cloneVectorStoreFile(vsf)
	p.mu.Lock()
	p.fileStatuses[vsfID] = vsf
	p.jobs[vsfID] = &jobControl{}
	p.mu.Unlock()
	select {
	case gen.jobQueue <- job:
		return snapshot, nil
	default:
		p.mu.Lock()
		delete(p.fileStatuses, vsfID)
		delete(p.jobs, vsfID)
		p.mu.Unlock()
		compCtx, compCancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer compCancel()
		err := p.manager.persistFileCountsLocked(compCtx, vectorStoreID, func(fc *FileCounts) {
			fc.InProgress--
			fc.Total--
		})
		if err != nil {
			return nil, errors.Join(ErrIngestionQueueFull, err)
		}
		return nil, ErrIngestionQueueFull
	}
}

// GetFileStatus returns the current status of a vector store file.
func (p *IngestionPipeline) GetFileStatus(vsfID string) (*VectorStoreFile, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()

	vsf, ok := p.fileStatuses[vsfID]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrVectorStoreFileNotFound, vsfID)
	}
	return cloneVectorStoreFile(vsf), nil
}

// ListFileStatuses returns all vector store files for a given vector store.
func (p *IngestionPipeline) ListFileStatuses(vectorStoreID string) []*VectorStoreFile {
	p.mu.RLock()
	defer p.mu.RUnlock()

	var result []*VectorStoreFile
	for _, vsf := range p.fileStatuses {
		if vsf.VectorStoreID == vectorStoreID {
			result = append(result, cloneVectorStoreFile(vsf))
		}
	}
	return result
}

// DetachFile removes a file's chunks from the backend and updates status. The
// attachment and its count stay until the chunks are gone, so a failed detach
// can be retried.
func (p *IngestionPipeline) DetachFile(ctx context.Context, vectorStoreID, vsfID string) error {
	p.mu.Lock()
	vsf, ok := p.fileStatuses[vsfID]
	if !ok || vsf.VectorStoreID != vectorStoreID {
		p.mu.Unlock()
		return fmt.Errorf("%w: %s", ErrVectorStoreFileNotFound, vsfID)
	}
	fileID := vsf.FileID
	var done chan struct{}
	if ctrl := p.jobs[vsfID]; ctrl != nil {
		done = ctrl.stop()
	}
	p.mu.Unlock()

	if done != nil {
		select {
		case <-done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if err := p.backend.DeleteByFileID(ctx, vectorStoreID, fileID); err != nil {
		return fmt.Errorf("failed to delete chunks: %w", err)
	}

	// Take p.mu inside the manager locks so the removal and decrement are visible together.
	remove := func(fc *FileCounts) bool {
		p.mu.Lock()
		defer p.mu.Unlock()
		vsf := p.fileStatuses[vsfID]
		if vsf == nil {
			return false
		}
		if fc != nil {
			switch vsf.Status {
			case "completed":
				fc.Completed--
			case "in_progress":
				fc.InProgress--
			case "failed":
				fc.Failed--
			}
			fc.Total--
		}
		delete(p.fileStatuses, vsfID)
		delete(p.jobs, vsfID)
		return true
	}

	countCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	err := p.manager.updateFileCounts(countCtx, vectorStoreID, remove)
	if errors.Is(err, ErrStoreNotFound) {
		remove(nil)
	} else if err != nil {
		logging.Warnf("Failed to persist file counts after detaching %s from %s: %v", vsfID, vectorStoreID, err)
	}
	return nil
}

// DeleteFile detaches a file from every vector store that holds it and then
// deletes it, so its chunks stop answering searches. When a detach fails the
// file and the attachment are kept and the error returned. Attachments to a
// store that was deleted are dropped.
func (p *IngestionPipeline) DeleteFile(ctx context.Context, fileID string) error {
	p.mu.Lock()
	var attached []*VectorStoreFile
	for _, vsf := range p.fileStatuses {
		if vsf.FileID == fileID {
			attached = append(attached, cloneVectorStoreFile(vsf))
			if ctrl := p.jobs[vsf.ID]; ctrl != nil && !ctrl.publishing {
				ctrl.stop()
			}
		}
	}
	p.mu.Unlock()

	for _, vsf := range attached {
		if err := p.DetachFile(ctx, vsf.VectorStoreID, vsf.ID); err != nil && !errors.Is(err, ErrVectorStoreFileNotFound) {
			return err
		}
	}
	return p.fileStore.DeleteContext(ctx, fileID)
}

// worker is the background goroutine that processes ingestion jobs.
func (p *IngestionPipeline) worker(gen *pipelineGeneration) {
	defer gen.wg.Done()

	for {
		select {
		case <-gen.rootCtx.Done():
			return
		case <-gen.stopCh:
			return
		case job, ok := <-gen.jobQueue:
			if !ok {
				return
			}
			p.processJob(gen.rootCtx, job)
		}
	}
}

// processJob executes the full ingestion pipeline for a single file. It derives
// all backend work from ctx, and checks ctx between stages so a Stop that
// cancels the lifecycle context aborts the job promptly instead of running to
// completion.
func (p *IngestionPipeline) processJob(ctx context.Context, job IngestionJob) {
	p.mu.Lock()
	ctrl := p.jobs[job.VectorStoreFileID]
	if ctrl == nil || ctrl.cancelled {
		delete(p.jobs, job.VectorStoreFileID)
		p.mu.Unlock()
		return
	}
	jobCtx, jobCancel := context.WithCancel(ctx)
	done := make(chan struct{})
	ctrl.cancel = jobCancel
	ctrl.done = done
	p.mu.Unlock()
	defer func() {
		jobCancel()
		p.mu.Lock()
		delete(p.jobs, job.VectorStoreFileID)
		close(done)
		p.mu.Unlock()
	}()
	p.ingest(jobCtx, job)
}

func (p *IngestionPipeline) ingest(ctx context.Context, job IngestionJob) {
	if err := ctx.Err(); err != nil {
		p.failJob(ctx, job, "cancelled", "ingestion cancelled before start")
		return
	}
	if err := p.manager.CheckEmbeddingCompatibility(job.VectorStoreID); err != nil {
		p.failJob(ctx, job, "embedding_incompatible", err.Error())
		return
	}

	// Step 1: Read file content.
	content, err := p.fileStore.Read(job.FileID)
	if err != nil {
		p.failJob(ctx, job, "read_error", fmt.Sprintf("failed to read file: %v", err))
		return
	}

	// Step 2: Get filename for parser.
	record, err := p.fileStore.Get(job.FileID)
	if err != nil {
		p.failJob(ctx, job, "metadata_error", fmt.Sprintf("failed to get file metadata: %v", err))
		return
	}

	// Step 3: Extract text.
	text, err := ExtractText(content, record.Filename)
	if err != nil {
		p.failJob(ctx, job, "parse_error", fmt.Sprintf("failed to extract text: %v", err))
		return
	}

	if err := ctx.Err(); err != nil {
		p.failJob(ctx, job, "cancelled", "ingestion cancelled before chunking")
		return
	}

	// Step 4: Chunk text.
	chunks := ChunkText(text, job.ChunkingStrategy)
	if len(chunks) == 0 {
		p.failJob(ctx, job, "empty_content", "file produced no text chunks")
		return
	}

	// Step 5: Embed each chunk.
	embeddedChunks, ok := p.embedChunks(ctx, job, record.Filename, chunks)
	if !ok {
		return
	}

	if err := ctx.Err(); err != nil {
		p.failJob(ctx, job, "cancelled", "ingestion cancelled before storage")
		return
	}

	// Step 6: Insert into backend.
	if err := p.manager.InsertChunks(ctx, job.VectorStoreID, embeddedChunks); err != nil {
		code := "storage_error"
		if ctx.Err() != nil {
			code = "cancelled"
		}
		p.failJob(ctx, job, code, fmt.Sprintf("failed to store chunks: %v", err))
		return
	}

	p.finishJob(ctx, job, nil)
}

// embedChunks embeds each chunk, checking ctx before each embedding call so a
// cancelled lifecycle context aborts promptly. On any error it fails the job
// and returns ok=false; the caller should stop processing.
func (p *IngestionPipeline) embedChunks(ctx context.Context, job IngestionJob, filename string, chunks []TextChunk) ([]EmbeddedChunk, bool) {
	embeddedChunks := make([]EmbeddedChunk, 0, len(chunks))
	for _, chunk := range chunks {
		if err := ctx.Err(); err != nil {
			p.failJob(ctx, job, "cancelled", fmt.Sprintf("ingestion cancelled before embedding chunk %d", chunk.ChunkIndex))
			return nil, false
		}

		embedding, err := p.embedder.Embed(ctx, chunk.Content)
		if err != nil {
			// A cooperative embedder returns context.Canceled/DeadlineExceeded
			// when the lifecycle root is cancelled during shutdown. That is an
			// intentional termination, not a backend fault, so record it with
			// the "cancelled" code rather than misclassifying it as an
			// embedding error in status/metrics.
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				p.failJob(ctx, job, "cancelled", fmt.Sprintf("ingestion cancelled while embedding chunk %d: %v", chunk.ChunkIndex, err))
				return nil, false
			}
			p.failJob(ctx, job, "embedding_error", fmt.Sprintf("failed to embed chunk %d: %v", chunk.ChunkIndex, err))
			return nil, false
		}

		embeddedChunks = append(embeddedChunks, EmbeddedChunk{
			ID:            fmt.Sprintf("%s_chunk_%d", job.FileID, chunk.ChunkIndex),
			FileID:        job.FileID,
			Filename:      filename,
			Content:       chunk.Content,
			Embedding:     embedding,
			ChunkIndex:    chunk.ChunkIndex,
			VectorStoreID: job.VectorStoreID,
		})
	}
	return embeddedChunks, true
}

func (p *IngestionPipeline) failJob(ctx context.Context, job IngestionJob, code, message string) {
	p.finishJob(ctx, job, &FileError{Code: code, Message: message})
}

func (p *IngestionPipeline) finishJob(ctx context.Context, job IngestionJob, failure *FileError) {
	p.mu.Lock()
	ctrl := p.jobs[job.VectorStoreFileID]
	if ctrl == nil || ctrl.cancelled {
		p.mu.Unlock()
		return
	}
	ctrl.publishing = true
	p.mu.Unlock()

	persistCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	_ = p.manager.updateFileCounts(persistCtx, job.VectorStoreID, func(fc *FileCounts) bool {
		p.mu.Lock()
		defer p.mu.Unlock()
		vsf := p.fileStatuses[job.VectorStoreFileID]
		if ctrl.cancelled || vsf == nil {
			return false
		}
		fc.InProgress--
		vsf.LastError = failure
		if failure != nil {
			fc.Failed++
			vsf.Status = "failed"
		} else {
			fc.Completed++
			vsf.Status = "completed"
		}
		return true
	})
}

func (p *IngestionPipeline) failQueuedJobs(ctx context.Context, queued []IngestionJob) error {
	failedByStore := make(map[string]int)
	p.mu.Lock()
	for _, job := range queued {
		ctrl := p.jobs[job.VectorStoreFileID]
		delete(p.jobs, job.VectorStoreFileID)
		vsf := p.fileStatuses[job.VectorStoreFileID]
		if ctrl == nil || ctrl.cancelled || vsf == nil {
			continue
		}
		vsf.Status = "failed"
		vsf.LastError = &FileError{
			Code:    "pipeline_stopped",
			Message: "ingestion pipeline stopped before processing job",
		}
		failedByStore[job.VectorStoreID]++
	}
	p.mu.Unlock()
	if len(failedByStore) == 0 {
		return nil
	}
	return p.manager.failQueuedFileCounts(ctx, failedByStore)
}
