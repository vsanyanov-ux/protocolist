import React, { useState, useEffect, useCallback } from 'react';
import { motion } from 'framer-motion';
import {
  ListTodo,
  CheckCircle2,
  AlertCircle,
  AlertTriangle,
  Clock,
  Loader2,
  ArrowLeft,
  FileDown,
  Search,
  Plus,
  X,
  Trash2,
  ExternalLink,
  Database,
  Users,
  Calendar,
  Target
} from 'lucide-react';

import {
  getRegistryStats,
  listActionItems,
  getActionItem,
  confirmActionItems,
  updateActionItemStatus,
  deleteActionItem,
  createManualActionItem,
  getDigest,
  searchMemory,
  listMeetings,
  getMeeting,
  getExportUrl
} from './api';

const STATUS_COLORS = {
  proposed: { bg: 'rgba(234, 179, 8, 0.15)', text: '#eab308' },
  open: { bg: 'rgba(59, 130, 246, 0.15)', text: '#3b82f6' },
  done: { bg: 'rgba(34, 197, 94, 0.15)', text: '#22c55e' },
  cancelled: { bg: 'rgba(107, 114, 128, 0.15)', text: '#6b7280' },
};

const STATUS_LABELS = {
  proposed: 'Не подтверждено',
  open: 'В работе',
  done: 'Выполнено',
  cancelled: 'Отменено',
};

const RegistryPanel = ({ onBack }) => {
  // ── Tabs ──
  const [tab, setTab] = useState('digest'); // digest | items | meetings | search

  // ── Digest ──
  const [digest, setDigest] = useState(null);
  const [digestLoading, setDigestLoading] = useState(true);

  // ── Action Items ──
  const PAGE_SIZE = 100;
  const [items, setItems] = useState([]);
  const [itemsLoading, setItemsLoading] = useState(false);
  const [itemsHasMore, setItemsHasMore] = useState(false);
  const [itemsFilter, setItemsFilter] = useState({ status: '', assignee: '', overdue: null });

  // ── Item Detail ──
  const [detailItem, setDetailItem] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);

  // ── Confirm ──
  const [selectedIds, setSelectedIds] = useState(new Set());
  const [confirming, setConfirming] = useState(false);

  // ── Manual create ──
  const [showManual, setShowManual] = useState(false);
  const [manualForm, setManualForm] = useState({ meeting_id: '', task: '', assignee: '', deadline: '' });
  const [manualSaving, setManualSaving] = useState(false);

  // ── Meetings ──
  const [meetings, setMeetings] = useState([]);
  const [meetingsLoading, setMeetingsLoading] = useState(false);
  const [meetingsHasMore, setMeetingsHasMore] = useState(false);
  const [meetingDetail, setMeetingDetail] = useState(null);
  const [meetingDetailLoading, setMeetingDetailLoading] = useState(false);

  // ── Search ──
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState(null);
  const [searchLoading, setSearchLoading] = useState(false);

  // ── Stats ──
  const [stats, setStats] = useState(null);

  // ── Fetch helpers ──
  const fetchDigest = useCallback(async () => {
    setDigestLoading(true);
    try {
      const d = await getDigest(7);
      setDigest(d);
    } catch (e) {
      console.error('Digest fetch error:', e);
    }
    setDigestLoading(false);
  }, []);

  const fetchStats = useCallback(async () => {
    try {
      const s = await getRegistryStats();
      setStats(s);
    } catch {
      // Stats are auxiliary: the panel still works without them.
    }
  }, []);

  const fetchItems = useCallback(async (filter = itemsFilter, { append = false, offset = 0 } = {}) => {
    setItemsLoading(true);
    try {
      const params = { limit: PAGE_SIZE, offset };
      if (filter.status) params.status = filter.status;
      if (filter.assignee) params.assignee = filter.assignee;
      if (filter.overdue !== null) params.overdue = filter.overdue;
      const result = await listActionItems(params);
      const fetched = result.action_items || [];
      setItems(prev => (append ? [...prev, ...fetched] : fetched));
      setItemsHasMore(
        typeof result.total === 'number'
          ? offset + fetched.length < result.total
          : fetched.length >= PAGE_SIZE
      );
    } catch (e) {
      console.error('Items fetch error:', e);
    }
    setItemsLoading(false);
  }, [itemsFilter]);

  const fetchMeetings = useCallback(async ({ append = false, offset = 0 } = {}) => {
    setMeetingsLoading(true);
    try {
      const result = await listMeetings(PAGE_SIZE, offset);
      const fetched = result.meetings || [];
      setMeetings(prev => (append ? [...prev, ...fetched] : fetched));
      setMeetingsHasMore(
        typeof result.total === 'number'
          ? offset + fetched.length < result.total
          : fetched.length >= PAGE_SIZE
      );
    } catch (e) {
      console.error('Meetings fetch error:', e);
    }
    setMeetingsLoading(false);
  }, []);

  // ── Initial loads ──
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [digestData, statsData] = await Promise.all([
          getDigest(7),
          getRegistryStats().catch(() => null),
        ]);
        if (cancelled) return;
        setDigest(digestData);
        if (statsData) setStats(statsData);
      } catch (e) {
        console.error('Registry initial load error:', e);
      }
      if (!cancelled) setDigestLoading(false);
    })();
    return () => { cancelled = true; };
  }, []);

  // ── Handlers ──

  const handleConfirmSelected = async () => {
    if (selectedIds.size === 0) return;
    setConfirming(true);
    try {
      await confirmActionItems(Array.from(selectedIds));
      setSelectedIds(new Set());
      await fetchItems();
      await fetchDigest();
      await fetchStats();
    } catch (e) {
      console.error('Confirm error:', e);
    }
    setConfirming(false);
  };

  const handleStatusUpdate = async (itemId, status, note = '') => {
    try {
      await updateActionItemStatus(itemId, status, note);
      if (detailItem) setDetailItem(prev => prev && prev.action_item?.id === itemId ? null : prev);
      await fetchItems();
      await fetchDigest();
      await fetchStats();
    } catch (e) {
      console.error('Status update error:', e);
    }
  };

  const handleDelete = async (itemId) => {
    if (!window.confirm('Удалить поручение?')) return;
    try {
      await deleteActionItem(itemId);
      setSelectedIds(prev => { const n = new Set(prev); n.delete(itemId); return n; });
      if (detailItem?.action_item?.id === itemId) setDetailItem(null);
      await fetchItems();
      await fetchDigest();
      await fetchStats();
    } catch (e) {
      console.error('Delete error:', e);
    }
  };

  const handleShowDetail = async (itemId) => {
    setDetailLoading(true);
    try {
      const detail = await getActionItem(itemId);
      setDetailItem(detail);
    } catch (e) {
      console.error('Detail fetch error:', e);
    }
    setDetailLoading(false);
  };

  const handleManualCreate = async (e) => {
    e.preventDefault();
    if (!manualForm.task || !manualForm.meeting_id) return;
    setManualSaving(true);
    try {
      await createManualActionItem(manualForm.meeting_id, manualForm.task, manualForm.assignee, manualForm.deadline);
      setShowManual(false);
      setManualForm({ meeting_id: '', task: '', assignee: '', deadline: '' });
      await fetchItems();
      await fetchDigest();
      await fetchStats();
    } catch (err) {
      console.error('Manual create error:', err);
    }
    setManualSaving(false);
  };

  const handleSearch = async () => {
    if (!searchQuery.trim()) return;
    setSearchLoading(true);
    try {
      const results = await searchMemory(searchQuery.trim(), 30);
      setSearchResults(results);
    } catch (e) {
      console.error('Search error:', e);
    }
    setSearchLoading(false);
  };

  const handleMeetingClick = async (meetingId) => {
    setMeetingDetailLoading(true);
    try {
      const detail = await getMeeting(meetingId);
      setMeetingDetail(detail);
    } catch (e) {
      console.error('Meeting detail error:', e);
    }
    setMeetingDetailLoading(false);
  };

  const toggleSelect = (id) => {
    setSelectedIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  // ── Render helpers ──

  const renderStatusBadge = (item) => {
    const status = item?.status || 'proposed';
    const colors = STATUS_COLORS[status] || STATUS_COLORS.proposed;
    const label = STATUS_LABELS[status] || status;
    const overdue = item?.overdue;
    return (
      <span style={{
        display: 'inline-flex', alignItems: 'center', gap: '0.3rem',
        padding: '0.2rem 0.5rem', borderRadius: '4px',
        background: overdue ? 'rgba(239, 68, 68, 0.15)' : colors.bg,
        color: overdue ? '#ef4444' : colors.text,
        fontSize: '0.75rem', fontWeight: 600, whiteSpace: 'nowrap'
      }}>
        {overdue && <AlertTriangle size={12} />}
        {status === 'done' && <CheckCircle2 size={12} />}
        {label}
        {overdue && ` (${item.days_overdue} дн.)`}
      </span>
    );
  };

  const renderItemRow = (item) => (
    <div key={item.id} className="registry-item-row"
      style={{
        display: 'flex', alignItems: 'center', gap: '0.75rem',
        padding: '0.75rem', borderRadius: '8px',
        background: 'rgba(255,255,255,0.03)',
        border: selectedIds.has(item.id) ? '1px solid var(--primary)' : '1px solid transparent',
        cursor: 'pointer', transition: 'all 0.2s'
      }}
      onClick={() => handleShowDetail(item.id)}
    >
      {item.status === 'proposed' && (
        <input type="checkbox"
          checked={selectedIds.has(item.id)}
          onChange={(e) => { e.stopPropagation(); toggleSelect(item.id); }}
          style={{ width: 16, height: 16, accentColor: 'var(--primary)', cursor: 'pointer' }}
        />
      )}
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontWeight: 600, fontSize: '0.9rem', marginBottom: '0.2rem' }}>{item.task}</div>
        <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', flexWrap: 'wrap', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          {item.assignee && <span><Users size={12} style={{ marginRight: '0.2rem' }} />{item.assignee}</span>}
          {item.deadline_date && <span><Calendar size={12} style={{ marginRight: '0.2rem' }} />{item.deadline_date}</span>}
          {!item.deadline_date && item.deadline_raw && <span><Calendar size={12} style={{ marginRight: '0.2rem' }} />{item.deadline_raw}</span>}
          {item.meeting_title && <span title={item.meeting_id}>{item.meeting_title}</span>}
          {item.grounded && <CheckCircle2 size={12} style={{ color: '#22c55e' }} title="Подтверждено стенограммой" />}
        </div>
      </div>
      <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
        {renderStatusBadge(item)}
        {item.status !== 'done' && item.status !== 'cancelled' && (
          <button className="registry-action-btn" title="Выполнено"
            onClick={(e) => { e.stopPropagation(); handleStatusUpdate(item.id, 'done', ''); }}>
            <CheckCircle2 size={14} />
          </button>
        )}
        <button className="registry-action-btn" title="Удалить"
          onClick={(e) => { e.stopPropagation(); handleDelete(item.id); }}>
          <Trash2 size={14} />
        </button>
      </div>
    </div>
  );

  // ── Views ──

  const renderDigest = () => {
    if (digestLoading) return <div className="loading-spinner"><Loader2 className="spin" size={32} /></div>;
    if (!digest) return <div className="empty-state">Не удалось загрузить дайджест</div>;

    const counts = digest.counts || {};
    const cards = [
      { label: 'Просрочено', value: counts.overdue, color: '#ef4444', icon: AlertTriangle },
      { label: 'Скоро срок', value: counts.due_soon, color: '#eab308', icon: Clock },
      { label: 'В работе', value: counts.open, color: '#3b82f6', icon: Target },
      { label: 'Не подтверждено', value: counts.unconfirmed, color: '#a855f7', icon: AlertCircle },
    ];

    return (
      <div>
        <h3 style={{ marginBottom: '1rem' }}>Контрольный дайджест</h3>
        <div className="stats-grid" style={{
          display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(160px, 1fr))',
          gap: '1rem', marginBottom: '2rem'
        }}>
          {cards.map(card => (
            <div key={card.label} className="stat-card glass-card" style={{ padding: '1.25rem', textAlign: 'center' }}>
              <card.icon size={24} style={{ color: card.color, marginBottom: '0.5rem' }} />
              <div style={{ fontSize: '2rem', fontWeight: 700, color: card.color }}>{card.value}</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{card.label}</div>
            </div>
          ))}
          {stats && (
            <div className="stat-card glass-card" style={{ padding: '1.25rem', textAlign: 'center' }}>
              <Database size={24} style={{ color: 'var(--primary)', marginBottom: '0.5rem' }} />
              <div style={{ fontSize: '2rem', fontWeight: 700, color: 'var(--primary)' }}>{stats.meetings}</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Совещаний</div>
              <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                {stats.action_items} поручений, {stats.grounding_rate}% grounded
              </div>
            </div>
          )}
        </div>

        {/* Overdue items */}
        {digest.overdue?.length > 0 && (
          <div style={{ marginBottom: '1.5rem' }}>
            <h4 style={{ color: '#ef4444', marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <AlertTriangle size={18} /> Просроченные поручения ({digest.overdue.length})
            </h4>
            {digest.overdue.slice(0, 5).map(renderItemRow)}
            {digest.overdue.length > 5 && <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.5rem' }}>… и ещё {digest.overdue.length - 5}</div>}
          </div>
        )}

        {/* Due soon */}
        {digest.due_soon?.length > 0 && (
          <div style={{ marginBottom: '1.5rem' }}>
            <h4 style={{ color: '#eab308', marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Clock size={18} /> Скоро истекает срок ({digest.due_soon.length})
            </h4>
            {digest.due_soon.slice(0, 5).map(renderItemRow)}
          </div>
        )}

        {/* Unconfirmed */}
        {digest.unconfirmed?.length > 0 && (
          <div style={{ marginBottom: '1.5rem' }}>
            <h4 style={{ color: '#a855f7', marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <AlertCircle size={18} /> Ожидают подтверждения ({digest.unconfirmed.length})
            </h4>
            {digest.unconfirmed.slice(0, 5).map(renderItemRow)}
          </div>
        )}

        {/* By assignee */}
        {digest.by_assignee?.length > 0 && (
          <div>
            <h4 style={{ marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Users size={18} /> Нагрузка по ответственным
            </h4>
            <div style={{ display: 'grid', gap: '0.5rem' }}>
              {digest.by_assignee.map(a => (
                <div key={a.assignee_key} style={{
                  display: 'flex', justifyContent: 'space-between', alignItems: 'center',
                  padding: '0.5rem 0.75rem', borderRadius: '6px',
                  background: 'rgba(255,255,255,0.03)'
                }}>
                  <span style={{ fontWeight: 600 }}>{a.assignee || a.assignee_key}</span>
                  <span style={{ display: 'flex', gap: '1rem', fontSize: '0.85rem' }}>
                    <span>в работе: <strong>{a.open}</strong></span>
                    {a.overdue > 0 && <span style={{ color: '#ef4444' }}>просрочено: <strong>{a.overdue}</strong></span>}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {(!digest.overdue?.length && !digest.due_soon?.length && !digest.unconfirmed?.length) && (
          <div className="empty-state" style={{ textAlign: 'center', padding: '2rem' }}>
            <CheckCircle2 size={48} style={{ color: '#22c55e', marginBottom: '1rem' }} />
            <p>В реестре нет активных поручений</p>
          </div>
        )}

        <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1rem' }}>
          <button className="primary-btn" style={{ fontSize: '0.85rem', padding: '0.5rem 1rem' }}
            onClick={() => { setTab('items'); fetchItems(); }}>
            <ListTodo size={16} /> Все поручения
          </button>
          <a href={getExportUrl('xlsx')} className="primary-btn" target="_blank" rel="noreferrer"
            style={{ fontSize: '0.85rem', padding: '0.5rem 1rem', textDecoration: 'none' }}>
            <FileDown size={16} /> Экспорт Excel
          </a>
        </div>
      </div>
    );
  };

  const renderActionItems = () => (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.75rem' }}>
        <h3 style={{ margin: 0 }}>Поручения</h3>
        <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap' }}>
          {/* Filter: status */}
          <select value={itemsFilter.status} onChange={e => {
            const f = { ...itemsFilter, status: e.target.value };
            setItemsFilter(f); fetchItems(f);
          }} style={selectStyle}>
            <option value="">Все статусы</option>
            <option value="proposed">Не подтверждено</option>
            <option value="open">В работе</option>
            <option value="done">Выполнено</option>
            <option value="cancelled">Отменено</option>
          </select>
          {/* Filter: overdue */}
          <select value={itemsFilter.overdue === null ? '' : itemsFilter.overdue ? 'overdue' : 'not_overdue'} onChange={e => {
            const val = e.target.value;
            const f = { ...itemsFilter, overdue: val === '' ? null : val === 'overdue' };
            setItemsFilter(f); fetchItems(f);
          }} style={selectStyle}>
            <option value="">Все сроки</option>
            <option value="overdue">Просроченные</option>
            <option value="not_overdue">Не просроченные</option>
          </select>
          <button className="primary-btn" style={{ fontSize: '0.8rem', padding: '0.4rem 0.75rem' }}
            onClick={() => { setShowManual(true); fetchMeetings(); }}>
            <Plus size={14} /> Добавить
          </button>
          {selectedIds.size > 0 && (
            <button className="primary-btn" style={{ fontSize: '0.8rem', padding: '0.4rem 0.75rem', background: 'rgba(34, 197, 94, 0.2)', borderColor: '#22c55e', color: '#22c55e' }}
              onClick={handleConfirmSelected} disabled={confirming}>
              {confirming ? <Loader2 className="spin" size={14} /> : <CheckCircle2 size={14} />}
              {' '}Подтвердить ({selectedIds.size})
            </button>
          )}
        </div>
      </div>

      {itemsLoading ? (
        <div className="loading-spinner"><Loader2 className="spin" size={32} /></div>
      ) : items.length === 0 ? (
        <div className="empty-state" style={{ textAlign: 'center', padding: '2rem' }}>
          <ListTodo size={48} style={{ color: 'var(--text-muted)', marginBottom: '1rem' }} />
          <p>Поручений не найдено</p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          {items.map(renderItemRow)}
          {itemsHasMore && (
            <button className="primary-btn" style={{ fontSize: '0.85rem', padding: '0.4rem 0.75rem', alignSelf: 'center', marginTop: '0.5rem' }}
              onClick={() => fetchItems(itemsFilter, { append: true, offset: items.length })} disabled={itemsLoading}>
              Загрузить ещё
            </button>
          )}
        </div>
      )}

      {/* Manual create modal */}
      {showManual && (
        <div className="modal-overlay" onClick={() => setShowManual(false)}>
          <form className="modal-content glass-card" onClick={e => e.stopPropagation()}
            onSubmit={handleManualCreate} style={{ maxWidth: 500, width: '90%' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
              <h4 style={{ margin: 0 }}>Новое поручение</h4>
              <button type="button" onClick={() => setShowManual(false)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}>
                <X size={20} />
              </button>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <select value={manualForm.meeting_id} required
                onChange={e => setManualForm(p => ({ ...p, meeting_id: e.target.value }))}
                className="registry-input" style={selectStyle}>
                <option value="">
                  {meetingsLoading ? 'Загрузка совещаний…' : 'Выберите совещание *'}
                </option>
                {meetings.map(m => (
                  <option key={m.id} value={m.id}>
                    {(m.title || m.id)}{m.meeting_date ? ` (${m.meeting_date})` : ''}
                  </option>
                ))}
              </select>
              {meetingsHasMore && (
                <button type="button" className="primary-btn" style={{ fontSize: '0.78rem', padding: '0.3rem 0.6rem', alignSelf: 'flex-start' }}
                  onClick={() => fetchMeetings({ append: true, offset: meetings.length })} disabled={meetingsLoading}>
                  {meetingsLoading ? 'Загрузка…' : 'Загрузить ещё совещания'}
                </button>
              )}
              <textarea placeholder="Формулировка поручения *" value={manualForm.task} required rows={2}
                onChange={e => setManualForm(p => ({ ...p, task: e.target.value }))}
                className="registry-input" style={{ ...inputStyle, resize: 'vertical' }} />
              <div style={{ display: 'flex', gap: '0.75rem' }}>
                <input placeholder="Ответственный" value={manualForm.assignee}
                  onChange={e => setManualForm(p => ({ ...p, assignee: e.target.value }))}
                  className="registry-input" style={{ ...inputStyle, flex: 1 }} />
                <input placeholder="Срок (свободно)" value={manualForm.deadline}
                  onChange={e => setManualForm(p => ({ ...p, deadline: e.target.value }))}
                  className="registry-input" style={{ ...inputStyle, flex: 1 }} />
              </div>
              <button type="submit" className="primary-btn" disabled={manualSaving} style={{ marginTop: '0.5rem' }}>
                {manualSaving ? <Loader2 className="spin" size={16} /> : <Plus size={16} />}
                {' '}Создать
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );

  const renderMeetings = () => (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
        <h3 style={{ margin: 0 }}>Совещания в реестре</h3>
        {meetingDetail && (
          <button className="primary-btn" style={{ fontSize: '0.85rem', padding: '0.4rem 0.75rem' }}
            onClick={() => setMeetingDetail(null)}>
            <ArrowLeft size={14} /> Назад к списку
          </button>
        )}
      </div>

      {meetingDetailLoading ? (
        <div className="loading-spinner"><Loader2 className="spin" size={32} /></div>
      ) : meetingDetail ? (
        <div>
          <h4 style={{ marginBottom: '0.5rem' }}>{meetingDetail.title || meetingDetail.id}</h4>
          <div style={{ display: 'flex', gap: '1rem', fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: '1rem', flexWrap: 'wrap' }}>
            {meetingDetail.meeting_date && <span><Calendar size={14} /> {meetingDetail.meeting_date}</span>}
            {meetingDetail.organization && <span>{meetingDetail.organization}</span>}
            {meetingDetail.participants && <span><Users size={14} /> {meetingDetail.participants}</span>}
          </div>
          <h5 style={{ marginBottom: '0.5rem' }}>Поручения ({meetingDetail.action_items?.length || 0})</h5>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
            {(meetingDetail.action_items || []).map(renderItemRow)}
          </div>
          <h5 style={{ margin: '1rem 0 0.5rem' }}>Решения ({meetingDetail.decisions?.length || 0})</h5>
          {(meetingDetail.decisions || []).map(d => (
            <div key={d.id} style={{
              padding: '0.5rem 0.75rem', borderRadius: '6px',
              background: 'rgba(255,255,255,0.03)', marginBottom: '0.5rem',
              fontSize: '0.9rem'
            }}>
              {d.text}
              {d.grounded && <CheckCircle2 size={12} style={{ color: '#22c55e', marginLeft: '0.5rem' }} title="Подтверждено" />}
            </div>
          ))}
        </div>
      ) : meetingsLoading ? (
        <div className="loading-spinner"><Loader2 className="spin" size={32} /></div>
      ) : meetings.length === 0 ? (
        <div className="empty-state" style={{ textAlign: 'center', padding: '2rem' }}>
          <Database size={48} style={{ color: 'var(--text-muted)', marginBottom: '1rem' }} />
          <p>В реестре пока нет совещаний</p>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>После первой обработки файла реестр пополнится автоматически</p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          {meetings.map(m => (
            <div key={m.id} className="registry-item-row" style={{
              display: 'flex', justifyContent: 'space-between', alignItems: 'center',
              padding: '0.75rem', borderRadius: '8px',
              background: 'rgba(255,255,255,0.03)', cursor: 'pointer',
              border: '1px solid transparent', transition: 'all 0.2s'
            }} onClick={() => handleMeetingClick(m.id)}>
              <div>
                <div style={{ fontWeight: 600 }}>{m.title || m.id}</div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', display: 'flex', gap: '0.75rem' }}>
                  <span>{m.meeting_date || '—'}</span>
                  {m.organization && <span>{m.organization}</span>}
                </div>
              </div>
              <div style={{ display: 'flex', gap: '1rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                <span>{m.decisions_count || 0} решений</span>
                <span>{m.items_count || 0} поручений</span>
                <ExternalLink size={14} />
              </div>
            </div>
          ))}
          <div style={{ display: 'flex', gap: '0.5rem', alignSelf: 'center', marginTop: '0.5rem' }}>
            {meetingsHasMore && (
              <button className="primary-btn" style={{ fontSize: '0.85rem', padding: '0.4rem 0.75rem' }}
                onClick={() => fetchMeetings({ append: true, offset: meetings.length })} disabled={meetingsLoading}>
                Загрузить ещё
              </button>
            )}
            <button className="primary-btn" style={{ fontSize: '0.85rem', padding: '0.4rem 0.75rem' }}
              onClick={() => fetchMeetings()}>
              <Loader2 size={14} /> Обновить
            </button>
          </div>
        </div>
      )}
    </div>
  );

  const renderSearch = () => (
    <div>
      <h3 style={{ marginBottom: '1rem' }}>Поиск по реестру</h3>
      <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1rem' }}>
        <input type="text" placeholder="Введите запрос (решения, поручения, совещания)…"
          value={searchQuery}
          onChange={e => setSearchQuery(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && handleSearch()}
          className="registry-input" style={{ ...inputStyle, flex: 1 }} />
        <button className="primary-btn" onClick={handleSearch} disabled={searchLoading}>
          {searchLoading ? <Loader2 className="spin" size={16} /> : <Search size={16} />}
          {' '}Найти
        </button>
      </div>
      {searchResults && (
        <div>
          {searchResults.decisions?.length > 0 && (
            <div style={{ marginBottom: '1.5rem' }}>
              <h4 style={{ marginBottom: '0.5rem', fontSize: '0.9rem' }}>Решения ({searchResults.decisions.length})</h4>
              {searchResults.decisions.slice(0, 10).map(d => (
                <div key={d.id} style={{
                  padding: '0.5rem 0.75rem', borderRadius: '6px',
                  background: 'rgba(255,255,255,0.03)', marginBottom: '0.3rem', fontSize: '0.85rem'
                }}>
                  {d.text}
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{d.meeting_title} · {d.meeting_date}</div>
                </div>
              ))}
            </div>
          )}
          {searchResults.action_items?.length > 0 && (
            <div style={{ marginBottom: '1.5rem' }}>
              <h4 style={{ marginBottom: '0.5rem', fontSize: '0.9rem' }}>Поручения ({searchResults.action_items.length})</h4>
              {searchResults.action_items.slice(0, 10).map(renderItemRow)}
            </div>
          )}
          {searchResults.meetings?.length > 0 && (
            <div style={{ marginBottom: '1.5rem' }}>
              <h4 style={{ marginBottom: '0.5rem', fontSize: '0.9rem' }}>Совещания ({searchResults.meetings.length})</h4>
              {searchResults.meetings.slice(0, 5).map(m => (
                <div key={m.id} style={{
                  padding: '0.5rem 0.75rem', borderRadius: '6px',
                  background: 'rgba(255,255,255,0.03)', marginBottom: '0.3rem', fontSize: '0.85rem',
                  cursor: 'pointer'
                }} onClick={() => { handleMeetingClick(m.id); setTab('meetings'); fetchMeetings(); }}>
                  {m.title || m.id}
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{m.meeting_date}</div>
                </div>
              ))}
            </div>
          )}
          {!searchResults.decisions?.length && !searchResults.action_items?.length && !searchResults.meetings?.length && (
            <div className="empty-state" style={{ textAlign: 'center', padding: '2rem' }}>
              <Search size={48} style={{ color: 'var(--text-muted)', marginBottom: '1rem' }} />
              <p>Ничего не найдено по запросу «{searchQuery}»</p>
            </div>
          )}
        </div>
      )}
    </div>
  );

  // ── Main render ──
  const tabs = [
    { id: 'digest', label: 'Дайджест', icon: Target },
    { id: 'items', label: 'Поручения', icon: ListTodo, onClick: () => fetchItems() },
    { id: 'meetings', label: 'Совещания', icon: Database, onClick: fetchMeetings },
    { id: 'search', label: 'Поиск', icon: Search },
  ];

  return (
    <motion.div
      key="registry-view"
      initial={{ opacity: 0, x: 20 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: -20 }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '1.5rem' }}>
        <button onClick={onBack} style={{
          background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer',
          display: 'flex', alignItems: 'center', gap: '0.5rem', padding: '0.5rem', borderRadius: '8px'
        }} className="hover-bg-glass">
          <ArrowLeft size={20} />
          <span>Назад</span>
        </button>
        <h2 style={{ margin: 0 }}>Реестр решений</h2>
        <div style={{ flex: 1 }} />
        <a href={getExportUrl('xlsx')} target="_blank" rel="noreferrer"
          style={{ color: 'var(--text-muted)', fontSize: '0.85rem', display: 'flex', alignItems: 'center', gap: '0.3rem', textDecoration: 'none' }}
          className="hover-bg-glass" title="Экспорт в Excel">
          <FileDown size={16} /> Excel
        </a>
        <a href={getExportUrl('csv')} target="_blank" rel="noreferrer"
          style={{ color: 'var(--text-muted)', fontSize: '0.85rem', display: 'flex', alignItems: 'center', gap: '0.3rem', textDecoration: 'none' }}
          className="hover-bg-glass" title="Экспорт в CSV">
          <FileDown size={16} /> CSV
        </a>
      </div>

      {/* Tabs */}
      <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1.5rem', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '0.75rem' }}>
        {tabs.map(t => (
          <button key={t.id} onClick={() => { setTab(t.id); if (t.onClick) t.onClick(); }} style={{
            display: 'flex', alignItems: 'center', gap: '0.4rem',
            padding: '0.5rem 1rem', borderRadius: '8px', border: 'none',
            background: tab === t.id ? 'rgba(79, 70, 229, 0.15)' : 'transparent',
            color: tab === t.id ? 'var(--primary)' : 'var(--text-muted)',
            fontWeight: tab === t.id ? 600 : 400,
            cursor: 'pointer', fontSize: '0.85rem', transition: 'all 0.2s'
          }}>
            <t.icon size={16} /> {t.label}
          </button>
        ))}
      </div>

      {/* Tab content */}
      {tab === 'digest' && renderDigest()}
      {tab === 'items' && renderActionItems()}
      {tab === 'meetings' && renderMeetings()}
      {tab === 'search' && renderSearch()}

      {/* Item Detail Modal */}
      {detailItem && (
        <div className="modal-overlay" onClick={() => setDetailItem(null)}>
          <div className="modal-content glass-card" onClick={e => e.stopPropagation()} style={{ maxWidth: 600, width: '90%' }}>
            {detailLoading ? (
              <div className="loading-spinner"><Loader2 className="spin" size={24} /></div>
            ) : (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'start', marginBottom: '1rem' }}>
                  <h4 style={{ margin: 0 }}>Поручение</h4>
                  <button onClick={() => setDetailItem(null)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}>
                    <X size={20} />
                  </button>
                </div>
                <div style={{ marginBottom: '1rem' }}>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '0.5rem' }}>{detailItem.action_item?.task}</div>
                  <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                    {detailItem.action_item?.assignee && <span><Users size={14} /> {detailItem.action_item.assignee}</span>}
                    {detailItem.action_item?.deadline_date && <span><Calendar size={14} /> {detailItem.action_item.deadline_date}</span>}
                    {renderStatusBadge(detailItem.action_item)}
                    {detailItem.action_item?.grounded && <span style={{ color: '#22c55e' }}><CheckCircle2 size={14} /> Подтверждено</span>}
                  </div>
                </div>
                {detailItem.action_item?.evidence_quote && (
                  <div style={{ padding: '0.75rem', borderRadius: '6px', background: 'rgba(255,255,255,0.03)', marginBottom: '1rem', fontSize: '0.85rem', fontStyle: 'italic', color: 'var(--text-muted)' }}>
                    «{detailItem.action_item.evidence_quote}»
                  </div>
                )}
                {detailItem.action_item?.close_note && (
                  <div style={{ marginBottom: '0.75rem', fontSize: '0.85rem' }}>
                    <strong>Примечание:</strong> {detailItem.action_item.close_note}
                  </div>
                )}
                {/* Events */}
                {detailItem.events?.length > 0 && (
                  <div>
                    <h5 style={{ fontSize: '0.85rem', marginBottom: '0.5rem' }}>История изменений</h5>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                      {detailItem.events.map((ev, i) => (
                        <div key={i}>{ev.event} · {ev.at?.slice(0, 16).replace('T', ' ')}</div>
                      ))}
                    </div>
                  </div>
                )}
                <div style={{ display: 'flex', gap: '0.5rem', marginTop: '1rem' }}>
                  {detailItem.action_item?.status === 'proposed' && (
                    <button className="primary-btn" onClick={() => { handleStatusUpdate(detailItem.action_item.id, 'open', ''); setDetailItem(null); }}>
                      <CheckCircle2 size={14} /> Подтвердить
                    </button>
                  )}
                  {detailItem.action_item?.status === 'open' && (
                    <button className="primary-btn" onClick={() => { handleStatusUpdate(detailItem.action_item.id, 'done', ''); setDetailItem(null); }}>
                      <CheckCircle2 size={14} /> Выполнено
                    </button>
                  )}
                  {(detailItem.action_item?.status === 'proposed' || detailItem.action_item?.status === 'open') && (
                    <button className="primary-btn" style={{ borderColor: '#6b7280', color: '#6b7280' }}
                      onClick={() => { handleStatusUpdate(detailItem.action_item.id, 'cancelled', ''); setDetailItem(null); }}>
                      Отменить
                    </button>
                  )}
                  <button className="primary-btn" style={{ borderColor: '#ef4444', color: '#ef4444' }}
                    onClick={() => { handleDelete(detailItem.action_item.id); setDetailItem(null); }}>
                    <Trash2 size={14} /> Удалить
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </motion.div>
  );
};

const inputStyle = {
  background: 'rgba(255,255,255,0.05)',
  border: '1px solid rgba(255,255,255,0.1)',
  borderRadius: '8px',
  padding: '0.6rem 0.75rem',
  color: 'inherit',
  fontSize: '0.85rem',
  outline: 'none',
  fontFamily: 'inherit',
};

const selectStyle = {
  ...inputStyle,
  cursor: 'pointer',
};

export default RegistryPanel;
