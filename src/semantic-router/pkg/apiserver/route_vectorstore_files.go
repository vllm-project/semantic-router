//go:build !windows

package apiserver

import (
	"errors"
	"net/http"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// AttachFileRequest represents a request to attach a file to a vector store.
type AttachFileRequest struct {
	FileID           string                        `json:"file_id"`
	ChunkingStrategy *vectorstore.ChunkingStrategy `json:"chunking_strategy,omitempty"`
}

func (s *ClassificationAPIServer) handleAttachFile(w http.ResponseWriter, r *http.Request) {
	pipeline := s.currentVectorStorePipeline()
	if pipeline == nil {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "VECTOR_STORE_DISABLED", "vector store feature is not enabled")
		return
	}

	path := strings.TrimPrefix(r.URL.Path, apiStorageVectorStoresPath+"/")
	id := strings.TrimSuffix(path, "/files")
	if id == "" || id == path {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", "vector store ID is required")
		return
	}

	var req AttachFileRequest
	if err := s.parseJSONRequestWithLimit(r, &req, maxVectorStoreJSONBodySize); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}

	if req.FileID == "" {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", "file_id is required")
		return
	}

	vsf, err := pipeline.AttachFileContext(r.Context(), id, req.FileID, req.ChunkingStrategy)
	if err != nil {
		switch {
		case errors.Is(err, vectorstore.ErrFileAlreadyAttached):
			s.writeErrorResponse(w, http.StatusConflict, "FILE_ALREADY_ATTACHED", err.Error())
		case errors.Is(err, vectorstore.ErrEmbeddingIncompatible):
			s.writeErrorResponse(w, http.StatusConflict, "EMBEDDING_REINDEX_REQUIRED", err.Error())
		case errors.Is(err, vectorstore.ErrStoreNotFound), errors.Is(err, vectorstore.ErrFileNotFound):
			s.writeErrorResponse(w, http.StatusNotFound, "NOT_FOUND", err.Error())
		case errors.Is(err, vectorstore.ErrUnsupportedFileFormat):
			s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_FILE_TYPE", err.Error())
		case errors.Is(err, vectorstore.ErrIngestionQueueFull):
			s.writeErrorResponse(w, http.StatusTooManyRequests, "QUEUE_FULL", err.Error())
		case errors.Is(err, vectorstore.ErrPipelineNotRunning):
			s.writeErrorResponse(w, http.StatusServiceUnavailable, "VECTOR_STORE_UNAVAILABLE", err.Error())
		default:
			s.writeErrorResponse(w, http.StatusInternalServerError, "ATTACH_ERROR", "failed to attach file")
		}
		return
	}

	s.writeJSONResponse(w, http.StatusOK, vsf)
}

func (s *ClassificationAPIServer) handleListVectorStoreFiles(w http.ResponseWriter, r *http.Request) {
	pipeline := s.currentVectorStorePipeline()
	if pipeline == nil {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "VECTOR_STORE_DISABLED", "vector store feature is not enabled")
		return
	}

	path := strings.TrimPrefix(r.URL.Path, apiStorageVectorStoresPath+"/")
	id := strings.TrimSuffix(path, "/files")
	if id == "" || id == path {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", "vector store ID is required")
		return
	}

	// An unknown store answers 404 like the store detail endpoint rather than
	// 200 with an empty list, which a client could read as a valid store that
	// has no attachments.
	manager := s.currentVectorStoreManager()
	if manager == nil {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "VECTOR_STORE_DISABLED", "vector store feature is not enabled")
		return
	}
	if _, err := manager.GetStore(id); err != nil {
		s.writeErrorResponse(w, http.StatusNotFound, "NOT_FOUND", err.Error())
		return
	}

	files := pipeline.ListFileStatuses(id)

	response := objectListResponse[*vectorstore.VectorStoreFile]{
		Object: "list",
		Data:   files,
	}
	s.writeJSONResponse(w, http.StatusOK, response)
}

func (s *ClassificationAPIServer) handleDetachFile(w http.ResponseWriter, r *http.Request) {
	pipeline := s.currentVectorStorePipeline()
	if pipeline == nil {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "VECTOR_STORE_DISABLED", "vector store feature is not enabled")
		return
	}

	path := strings.TrimPrefix(r.URL.Path, apiStorageVectorStoresPath+"/")
	parts := strings.SplitN(path, "/files/", 2)
	if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", "vector store ID and file ID are required")
		return
	}

	storeID := parts[0]
	vsfID := parts[1]

	if err := pipeline.DetachFile(r.Context(), storeID, vsfID); err != nil {
		if errors.Is(err, vectorstore.ErrVectorStoreFileNotFound) || errors.Is(err, vectorstore.ErrStoreNotFound) {
			s.writeErrorResponse(w, http.StatusNotFound, "NOT_FOUND", err.Error())
		} else {
			s.writeErrorResponse(w, http.StatusInternalServerError, "DELETE_FAILED", "failed to detach file")
		}
		return
	}

	s.writeJSONResponse(w, http.StatusOK, objectDeletedResponse{
		ID:      vsfID,
		Object:  "vector_store.file.deleted",
		Deleted: true,
	})
}
