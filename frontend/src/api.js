import axios from 'axios';

export const API_BASE_URL = '/api';

const api = axios.create({
  baseURL: API_BASE_URL,
});

// Add interceptor to include password in all axios requests
api.interceptors.request.use((config) => {
  const pwd = localStorage.getItem('protocolist_password');
  if (pwd) {
    config.headers['X-App-Password'] = pwd;
  }
  return config;
});

export const uploadMeeting = async (file, email, provider, existingFileId = null, forceCpu = false, sessionId = null, sendEmail = true, context = null) => {
  const formData = new FormData();
  
  if (file) {
    formData.append('file', file, file.name || 'blob');
  }
  
  if (email) formData.append('email', email);
  if (provider) formData.append('provider', provider);
  if (existingFileId) formData.append('existing_file_id', existingFileId);
  if (forceCpu) formData.append('force_cpu', 'true');
  if (sessionId) formData.append('session_id', sessionId);
  formData.append('send_email', sendEmail ? 'true' : 'false');
  if (context) formData.append('context', context);

  const url = `${API_BASE_URL}/process-meeting`;
  const pwd = localStorage.getItem('protocolist_password');

  const response = await fetch(url, {
    method: 'POST',
    body: formData,
    headers: pwd ? { 'X-App-Password': pwd } : {},
    // Note: Do NOT set Content-Type header, fetch will handle it with boundary
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    const error = new Error(errorData.detail || 'Upload failed');
    error.response = { data: errorData };
    throw error;
  }

  return response.json();
};

export const getProcessingStatus = async (fileId) => {
  const response = await api.get(`/status/${fileId}`);
  return response.data;
};

export const getSystemInfo = async () => {
  const response = await api.get('/info');
  return response.data;
};

export const getHistory = async (limit = 50) => {
  const response = await api.get(`/history?limit=${limit}`);
  return response.data;
};

export const getHealth = async () => {
  const response = await api.get('/health');
  return response.data;
};

// ── Registry API ──────────────────────────────────────────────────────────

export const getRegistryStats = async () => {
  const response = await api.get('/registry/stats');
  return response.data;
};

export const listMeetings = async (limit = 50, offset = 0) => {
  const response = await api.get(`/meetings?limit=${limit}&offset=${offset}`);
  return response.data;
};

export const getMeeting = async (fileId) => {
  const response = await api.get(`/meetings/${fileId}`);
  return response.data;
};

export const listDecisions = async (params = {}) => {
  const qs = new URLSearchParams();
  if (params.meeting_id) qs.set('meeting_id', params.meeting_id);
  if (params.q) qs.set('q', params.q);
  if (params.limit) qs.set('limit', params.limit);
  if (params.offset) qs.set('offset', params.offset);
  const response = await api.get(`/decisions?${qs.toString()}`);
  return response.data;
};

export const listActionItems = async (params = {}) => {
  const qs = new URLSearchParams();
  if (params.status) qs.set('status', params.status);
  if (params.assignee) qs.set('assignee', params.assignee);
  if (params.overdue !== undefined) qs.set('overdue', params.overdue ? 'true' : 'false');
  if (params.meeting_id) qs.set('meeting_id', params.meeting_id);
  if (params.include_proposed !== undefined) qs.set('include_proposed', params.include_proposed ? 'true' : 'false');
  if (params.limit) qs.set('limit', params.limit);
  if (params.offset) qs.set('offset', params.offset);
  const response = await api.get(`/action-items?${qs.toString()}`);
  return response.data;
};

export const getActionItem = async (itemId) => {
  const response = await api.get(`/action-items/${itemId}`);
  return response.data;
};

export const confirmActionItems = async (itemIds) => {
  const response = await api.post('/action-items/confirm', { item_ids: itemIds });
  return response.data;
};

export const updateActionItemStatus = async (itemId, status, note = '', deadlineDate = null) => {
  const payload = { status, note };
  if (deadlineDate) payload.deadline_date = deadlineDate;
  const response = await api.post(`/action-items/${itemId}/status`, payload);
  return response.data;
};

export const createManualActionItem = async (meetingId, task, assignee = '', deadline = '') => {
  const response = await api.post('/action-items', { meeting_id: meetingId, task, assignee, deadline });
  return response.data;
};

export const deleteActionItem = async (itemId) => {
  const response = await api.delete(`/action-items/${itemId}`);
  return response.data;
};

export const getDigest = async (dueSoonDays = 7) => {
  const response = await api.get(`/digest?due_soon_days=${dueSoonDays}`);
  return response.data;
};

export const searchMemory = async (q, limit = 20) => {
  const response = await api.get(`/memory/search?q=${encodeURIComponent(q)}&limit=${limit}`);
  return response.data;
};

export const getRelatedMeetings = async (fileId, limit = 5) => {
  const response = await api.get(`/memory/related?file_id=${encodeURIComponent(fileId)}&limit=${limit}`);
  return response.data;
};

export const getExportUrl = (format = 'xlsx') => {
  const pwd = localStorage.getItem('protocolist_password');
  const base = API_BASE_URL || '/api';
  return `${base}/registry/export.xlsx?format=${format}${pwd ? `&password=${encodeURIComponent(pwd)}` : ''}`;
};

export default api;

