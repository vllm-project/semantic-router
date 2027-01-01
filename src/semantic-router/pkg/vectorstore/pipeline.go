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
	ErrFileAlreadyAttached     = errors.New("file is already attached to vector store")
	ErrVectorStoreFileNotFound = errors.New("vector store file not found")
	ErrIngestionQueueFull      = errors.New("ingestion queue is full")
	ErrPipelineNotRunning      = errors.New("ingestion pipeline is not running")
)

type storeFileKey struct {
	storeID, fileID string
}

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

const (
	defaultStopTimeout        = 25 * time.Second
	defaultIngestionBatchSize = 128
	cleanupPendingErrorCode   = "cleanup_pending"
	cleanupRecoveredErrorCode = "cleanup_recovered"
)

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
	registry     VectorStoreFileRegistry
	byStoreFile  map[storeFileKey]string
	backend      VectorStoreBackend
	fileStore    *FileStore
	manager      *Manager
	embedder     Embedder
	workers      int
	queueSize    int
	batchSize    int
	lifecycleMu  sync.Mutex
	mu           sync.RWMutex
	jobs         map[string]*jobControl
	fileStatuses map[string]*VectorStoreFile
	state        lifecycleState
	generation   *pipelineGeneration
}

// PipelineConfig holds configuration for the ingestion pipeline.
type PipelineConfig struct {
	Registry  VectorStoreFileRegistry
	Workers   int
	QueueSize int
	BatchSize int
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
	batchSize := cfg.BatchSize
	if batchSize <= 0 {
		batchSize = defaultIngestionBatchSize
	}

	if cfg.Registry == nil {
		cfg.Registry = NewMemoryMetadataRegistry()
	}
	p := &IngestionPipeline{
		registry:     cfg.Registry,
		byStoreFile:  make(map[storeFileKey]string),
		backend:      backend,
		fileStore:    fileStore,
		manager:      manager,
		embedder:     embedder,
		workers:      workers,
		queueSize:    queueSize,
		batchSize:    batchSize,
		jobs:         make(map[string]*jobControl),
		fileStatuses: make(map[string]*VectorStoreFile),
		state:        stateStopped,
	}
	manager.registerLifecycleHooks(p.cancelStoreJobs, p.registry.DeleteVectorStoreFilesByStore, p.removeStoreFiles)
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
	for _, vsf := range p.fileStatuses {
		if vsf.VectorStoreID == id {
			p.removeFileLocked(vsf)
		}
	}
}

func (p *IngestionPipeline) removeFileLocked(vsf *VectorStoreFile) {
	delete(p.fileStatuses, vsf.ID)
	delete(p.byStoreFile, storeFileKey{vsf.VectorStoreID, vsf.FileID})
	delete(p.jobs, vsf.ID)
}

// LoadFromRegistry restores attachments and reconciles interrupted jobs before Start.
func (p *IngestionPipeline) LoadFromRegistry(ctx context.Context) error {
	files, err := p.registry.ListVectorStoreFiles(ctx)
	if err != nil {
		return fmt.Errorf("load vector store attachments: %w", err)
	}
	statuses := make(map[string]*VectorStoreFile, len(files))
	byStoreFile := make(map[storeFileKey]string, len(files))
	countsByStore := make(map[string]FileCounts)
	for _, vsf := range files {
		if _, err := p.manager.GetStore(vsf.VectorStoreID); err != nil {
			if err := p.registry.DeleteVectorStoreFile(ctx, vsf.ID); err != nil {
				return fmt.Errorf("delete orphan attachment %s: %w", vsf.ID, err)
			}
			continue
		}
		if needsStartupCleanup(vsf) {
			if err := p.reconcilePendingAttachment(ctx, vsf); err != nil {
				return err
			}
		}
		counts := countsByStore[vsf.VectorStoreID]
		switch vsf.Status {
		case "completed":
			counts.Completed++
		case "failed":
			counts.Failed++
		default:
			return fmt.Errorf("attachment %s has unknown status %q", vsf.ID, vsf.Status)
		}
		counts.Total++
		countsByStore[vsf.VectorStoreID] = counts
		statuses[vsf.ID] = cloneVectorStoreFile(vsf)
		byStoreFile[storeFileKey{vsf.VectorStoreID, vsf.FileID}] = vsf.ID
	}
	if err := p.manager.reconcileFileCounts(ctx, countsByStore); err != nil {
		return err
	}
	p.mu.Lock()
	p.fileStatuses = statuses
	p.byStoreFile = byStoreFile
	p.mu.Unlock()
	return nil
}

func (p *IngestionPipeline) deleteChunksAllowMissingCollection(ctx context.Context, vectorStoreID, fileID string) error {
	if err := p.backend.DeleteByFileID(ctx, vectorStoreID, fileID); err != nil {
		exists, checkErr := p.backend.CollectionExists(ctx, vectorStoreID)
		if checkErr != nil || exists {
			return errors.Join(err, checkErr)
		}
	}
	return nil
}

func needsStartupCleanup(vsf *VectorStoreFile) bool {
	return vsf.Status == "in_progress" ||
		(vsf.Status == "failed" && vsf.LastError != nil && vsf.LastError.Code == cleanupPendingErrorCode)
}

func (p *IngestionPipeline) reconcilePendingAttachment(ctx context.Context, vsf *VectorStoreFile) error {
	if err := p.deleteChunksAllowMissingCollection(ctx, vsf.VectorStoreID, vsf.FileID); err != nil {
		return fmt.Errorf("clean up interrupted attachment %s: %w", vsf.ID, err)
	}
	if vsf.Status == "in_progress" {
		vsf.Status = "failed"
		vsf.LastError = &FileError{Code: "interrupted", Message: "ingestion interrupted by router restart"}
	} else {
		vsf.LastError = &FileError{Code: cleanupRecoveredErrorCode, Message: "partial chunks cleaned up after router restart"}
	}
	if err := p.registry.SaveVectorStoreFile(ctx, cloneVectorStoreFile(vsf)); err != nil {
		return fmt.Errorf("persist interrupted attachment %s: %w", vsf.ID, err)
	}
	return nil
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
	if err := p.failQueuedJobs(ctx, queued); err != nil {
		logging.Warnf("Failed to persist queued ingestion failures: %v", err)
	}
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

	p.manager.writeMu.Lock()
	defer p.manager.writeMu.Unlock()
	if err := p.manager.CheckEmbeddingCompatibility(vectorStoreID); err != nil {
		return nil, err
	}
	key := storeFileKey{vectorStoreID, fileID}
	if err := p.checkAttachAdmissionLocked(key); err != nil {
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

	saveCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if err := saveCtx.Err(); err != nil {
		return nil, err
	}
	if err := p.registry.SaveVectorStoreFile(saveCtx, cloneVectorStoreFile(vsf)); err != nil {
		return nil, fmt.Errorf("persist attachment %s: %w", vsfID, err)
	}
	if err := p.manager.persistFileCountsLocked(saveCtx, vectorStoreID, func(fc *FileCounts) {
		fc.InProgress++
		fc.Total++
	}); err != nil {
		rollbackErr := p.rollbackAttachment(ctx, vsfID)
		if rollbackErr != nil {
			p.retainFailedAttachmentLocked(vsf, key, err, false)
		}
		return nil, errors.Join(err, rollbackErr)
	}

	job := IngestionJob{
		VectorStoreFileID: vsfID,
		VectorStoreID:     vectorStoreID,
		FileID:            fileID,
		ChunkingStrategy:  vsf.ChunkingStrategy,
	}

	snapshot := cloneVectorStoreFile(vsf)
	if err := p.enqueueJob(vsf, key, job); err != nil {
		if deleteErr := p.rollbackAttachment(ctx, vsfID); deleteErr != nil {
			p.retainFailedAttachmentLocked(vsf, key, err, true)
			return nil, errors.Join(err, deleteErr)
		}
		compCtx, compCancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer compCancel()
		countErr := p.manager.updateFileCountsLocked(compCtx, vectorStoreID, func(fc *FileCounts) bool {
			fc.InProgress--
			fc.Total--
			return true
		})
		return nil, errors.Join(err, countErr)
	}
	return snapshot, nil
}

func (p *IngestionPipeline) retainFailedAttachmentLocked(vsf *VectorStoreFile, key storeFileKey, cause error, countedInProgress bool) {
	vsf.Status = "failed"
	vsf.LastError = &FileError{
		Code:    "attach_failed",
		Message: cause.Error(),
	}
	_, _ = p.manager.applyFileCountsLocked(vsf.VectorStoreID, func(fc *FileCounts) bool {
		if countedInProgress {
			fc.InProgress--
		} else {
			fc.Total++
		}
		fc.Failed++
		p.mu.Lock()
		p.fileStatuses[vsf.ID] = vsf
		p.byStoreFile[key] = vsf.ID
		p.mu.Unlock()
		return true
	})
}

func (p *IngestionPipeline) checkAttachAdmissionLocked(key storeFileKey) error {
	p.lifecycleMu.Lock()
	defer p.lifecycleMu.Unlock()
	p.mu.RLock()
	gen := p.generation
	running := p.state == stateRunning
	existing := p.fileStatuses[p.byStoreFile[key]]
	var existingStatus string
	if existing != nil {
		existingStatus = existing.Status
	}
	p.mu.RUnlock()
	if !running || gen == nil {
		return ErrPipelineNotRunning
	}
	if existingStatus != "" {
		return fmt.Errorf("%w: file %s in store %s (status: %s)", ErrFileAlreadyAttached, key.fileID, key.storeID, existingStatus)
	}
	if len(gen.jobQueue) >= cap(gen.jobQueue) {
		return ErrIngestionQueueFull
	}
	return nil
}

func (p *IngestionPipeline) enqueueJob(vsf *VectorStoreFile, key storeFileKey, job IngestionJob) error {
	p.lifecycleMu.Lock()
	defer p.lifecycleMu.Unlock()
	p.mu.Lock()
	gen := p.generation
	if p.state != stateRunning || gen == nil {
		p.mu.Unlock()
		return ErrPipelineNotRunning
	}
	p.fileStatuses[vsf.ID] = vsf
	p.byStoreFile[key] = vsf.ID
	p.jobs[vsf.ID] = &jobControl{}
	p.mu.Unlock()
	select {
	case gen.jobQueue <- job:
		return nil
	default:
		p.mu.Lock()
		p.removeFileLocked(vsf)
		p.mu.Unlock()
		return ErrIngestionQueueFull
	}
}

func (p *IngestionPipeline) rollbackAttachment(ctx context.Context, id string) error {
	rollbackCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	if err := p.registry.DeleteVectorStoreFile(rollbackCtx, id); err != nil && !errors.Is(err, ErrVectorStoreFileNotFound) {
		return fmt.Errorf("roll back attachment %s: %w", id, err)
	}
	return nil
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

	result := []*VectorStoreFile{}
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
		if ctrl.publishing {
			done = ctrl.done
		} else {
			done = ctrl.stop()
		}
	}
	p.mu.Unlock()

	if done != nil {
		select {
		case <-done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if err := p.deleteChunksAllowMissingCollection(ctx, vectorStoreID, fileID); err != nil {
		return fmt.Errorf("failed to delete chunks: %w", err)
	}

	p.manager.writeMu.Lock()
	defer p.manager.writeMu.Unlock()
	p.mu.RLock()
	_, ok = p.fileStatuses[vsfID]
	p.mu.RUnlock()
	if !ok {
		return nil
	}
	if err := p.registry.DeleteVectorStoreFile(ctx, vsfID); err != nil && !errors.Is(err, ErrVectorStoreFileNotFound) {
		return fmt.Errorf("delete attachment %s: %w", vsfID, err)
	}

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
		p.removeFileLocked(vsf)
		return true
	}

	countCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	err := p.manager.updateFileCountsLocked(countCtx, vectorStoreID, remove)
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

type ingestFailure struct {
	fileErr *FileError
}

func (e *ingestFailure) Error() string {
	return e.fileErr.Message
}

func (p *IngestionPipeline) isJobCancelled(vsfID string) bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	ctrl := p.jobs[vsfID]
	return ctrl == nil || ctrl.cancelled
}

func (p *IngestionPipeline) readAndExtractText(fileID string) (string, string, *FileError) {
	content, err := p.fileStore.Read(fileID)
	if err != nil {
		return "", "", &FileError{Code: "read_error", Message: fmt.Sprintf("failed to read file: %v", err)}
	}
	record, err := p.fileStore.Get(fileID)
	if err != nil {
		return "", "", &FileError{Code: "metadata_error", Message: fmt.Sprintf("failed to get file metadata: %v", err)}
	}
	text, err := ExtractText(content, record.Filename)
	if err != nil {
		return "", "", &FileError{Code: "parse_error", Message: fmt.Sprintf("failed to extract text: %v", err)}
	}
	return record.Filename, text, nil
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

	filename, text, extractFailure := p.readAndExtractText(job.FileID)
	if extractFailure != nil {
		p.finishJob(ctx, job, extractFailure)
		return
	}

	if err := ctx.Err(); err != nil {
		p.failJob(ctx, job, "cancelled", "ingestion cancelled before chunking")
		return
	}

	failure, insertAttempted := p.ingestTextBatches(ctx, job, filename, text)
	if failure != nil {
		p.failIngest(ctx, job, failure, insertAttempted)
		return
	}

	p.finishJob(ctx, job, nil)
}

func (p *IngestionPipeline) ingestTextBatches(ctx context.Context, job IngestionJob, filename, text string) (*FileError, bool) {
	var batch []EmbeddedChunk
	chunkCount := 0
	insertAttempted := false

	flushBatch := func() *FileError {
		if len(batch) == 0 {
			return nil
		}
		if err := ctx.Err(); err != nil {
			return &FileError{Code: "cancelled", Message: "ingestion cancelled before storage"}
		}
		insertAttempted = true
		if err := p.manager.insertChunkBatch(ctx, job.VectorStoreID, batch); err != nil {
			code := "storage_error"
			if ctx.Err() != nil {
				code = "cancelled"
			}
			return &FileError{Code: code, Message: fmt.Sprintf("failed to store chunks: %v", err)}
		}
		batch = nil
		return nil
	}

	err := forEachChunk(text, job.ChunkingStrategy, func(chunk TextChunk) error {
		chunkCount++
		if err := ctx.Err(); err != nil {
			return &ingestFailure{fileErr: &FileError{
				Code:    "cancelled",
				Message: fmt.Sprintf("ingestion cancelled before embedding chunk %d", chunk.ChunkIndex),
			}}
		}

		embedding, embedErr := p.embedder.Embed(ctx, chunk.Content)
		if embedErr != nil {
			if errors.Is(embedErr, context.Canceled) || errors.Is(embedErr, context.DeadlineExceeded) {
				return &ingestFailure{fileErr: &FileError{
					Code:    "cancelled",
					Message: fmt.Sprintf("ingestion cancelled while embedding chunk %d: %v", chunk.ChunkIndex, embedErr),
				}}
			}
			return &ingestFailure{fileErr: &FileError{
				Code:    "embedding_error",
				Message: fmt.Sprintf("failed to embed chunk %d: %v", chunk.ChunkIndex, embedErr),
			}}
		}

		if batch == nil {
			batch = make([]EmbeddedChunk, 0, p.batchSize)
		}
		batch = append(batch, EmbeddedChunk{
			ID:            fmt.Sprintf("%s_chunk_%d", job.FileID, chunk.ChunkIndex),
			FileID:        job.FileID,
			Filename:      filename,
			Content:       chunk.Content,
			Embedding:     embedding,
			ChunkIndex:    chunk.ChunkIndex,
			VectorStoreID: job.VectorStoreID,
		})
		if len(batch) >= p.batchSize {
			if failure := flushBatch(); failure != nil {
				return &ingestFailure{fileErr: failure}
			}
		}
		return nil
	})
	if err != nil {
		var failed *ingestFailure
		if errors.As(err, &failed) {
			return failed.fileErr, insertAttempted
		}
		return &FileError{Code: "ingestion_error", Message: err.Error()}, insertAttempted
	}
	if chunkCount == 0 {
		return &FileError{Code: "empty_content", Message: "file produced no text chunks"}, false
	}
	if failure := flushBatch(); failure != nil {
		return failure, insertAttempted
	}
	if err := ctx.Err(); err != nil {
		return &FileError{Code: "cancelled", Message: "ingestion cancelled before flush"}, insertAttempted
	}
	if err := p.manager.flushChunkBatches(ctx, job.VectorStoreID); err != nil {
		code := "storage_error"
		if ctx.Err() != nil {
			code = "cancelled"
		}
		return &FileError{Code: code, Message: fmt.Sprintf("failed to flush chunks: %v", err)}, insertAttempted
	}
	return nil, insertAttempted
}

func (p *IngestionPipeline) failIngest(ctx context.Context, job IngestionJob, failure *FileError, insertAttempted bool) {
	if p.isJobCancelled(job.VectorStoreFileID) {
		return
	}
	if insertAttempted {
		cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		if err := p.deleteChunksAllowMissingCollection(cleanupCtx, job.VectorStoreID, job.FileID); err != nil {
			logging.Warnf("Failed to clean up partial chunks for %s in %s: %v", job.FileID, job.VectorStoreID, err)
			failure = &FileError{
				Code:    cleanupPendingErrorCode,
				Message: fmt.Sprintf("%s (partial cleanup failed: %v)", failure.Message, err),
			}
		}
	}
	p.finishJob(ctx, job, failure)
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

	p.manager.writeMu.Lock()
	defer p.manager.writeMu.Unlock()
	var snapshot *VectorStoreFile
	store, err := p.manager.applyFileCountsLocked(job.VectorStoreID, func(fc *FileCounts) bool {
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
		snapshot = cloneVectorStoreFile(vsf)
		return true
	})
	if err != nil || store == nil || snapshot == nil {
		return
	}
	persistCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	if err := p.registry.SaveVectorStoreFile(persistCtx, snapshot); err != nil {
		logging.Warnf("Failed to persist attachment %s: %v", snapshot.ID, err)
	}
	if err := p.manager.registry.SaveStore(persistCtx, store); err != nil {
		logging.Warnf("Failed to persist file counts for %s: %v", store.ID, err)
	}
}

func (p *IngestionPipeline) failQueuedJobs(ctx context.Context, queued []IngestionJob) error {
	if len(queued) == 0 {
		return nil
	}
	p.manager.writeMu.Lock()
	defer p.manager.writeMu.Unlock()
	failed := make([]*VectorStoreFile, 0, len(queued))
	stores, applyErr := p.manager.applyQueuedFileCountsLocked(func() map[string]int {
		failedByStore := make(map[string]int)
		p.mu.Lock()
		defer p.mu.Unlock()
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
			failed = append(failed, cloneVectorStoreFile(vsf))
		}
		return failedByStore
	})
	if len(failed) == 0 {
		return applyErr
	}
	var errs []error
	if applyErr != nil {
		errs = append(errs, applyErr)
	}
	for _, vsf := range failed {
		if err := ctx.Err(); err != nil {
			errs = append(errs, err)
			break
		}
		if err := p.registry.SaveVectorStoreFile(ctx, vsf); err != nil {
			errs = append(errs, fmt.Errorf("persist queued attachment %s: %w", vsf.ID, err))
		}
	}
	return errors.Join(errors.Join(errs...), p.manager.persistStoresLocked(ctx, stores))
}
