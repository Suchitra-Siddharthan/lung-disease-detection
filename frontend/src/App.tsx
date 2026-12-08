import { useEffect, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts'

type ModelKey = 'svm' | 'rf' | 'knn'
type ModelSelect = 'all' | ModelKey
type Section = 'overview' | 'analysis' | 'explain' | 'models'
type StepStatus = 'pending' | 'active' | 'completed' | 'skipped' | 'failed'
type ProgressStep = { title: string; description: string; status: StepStatus }
type Probabilities = Record<string, number>
type GroupContribution = { group: string; description: string; value: number }
type Explanation = {
  available: boolean
  status?: string
  message?: string
  predicted_class?: string
  fidelity?: number
  additivity_validated?: boolean
  groups?: GroupContribution[]
}
type ModelResult = { class_name: string; probabilities?: Probabilities } | { error: string }
type PredictResponse = {
  available_models: string[]
  results: Partial<Record<ModelKey, ModelResult>>
  prediction_context: string
  feature_insights?: { average_probabilities?: Probabilities }
}
type ExplainResponse = {
  explanations: Partial<Record<ModelKey, { lime?: Explanation; shap?: Explanation }>>
  error?: string
}

const API_BASE = 'http://localhost:5000'
const MODELS: ModelKey[] = ['svm', 'rf', 'knn']
const NAMES: Record<ModelKey, string> = { svm: 'SVM', rf: 'Random Forest', knn: 'KNN' }
const COLORS: Record<string, string> = { COVID: 'rose', Pneumonia: 'amber', Normal: 'teal' }
const CHART_COLORS: Record<string, string> = { COVID: '#d8787b', Pneumonia: '#dca24d', Normal: '#49a08f' }
const INITIAL_STEPS: ProgressStep[] = [
  { title: 'Preparing analysis', description: 'Retrieving the uploaded image, prediction results and cached feature vector.', status: 'pending' },
  { title: 'Preparing selected models', description: 'Confirming selected models and which explanation methods are supported.', status: 'pending' },
  { title: 'Generating LIME explanations', description: 'Generating fresh local explanations for the selected models.', status: 'pending' },
  { title: 'Generating SHAP explanations', description: 'Generating supported SHAP explanations and marking unsupported methods as skipped.', status: 'pending' },
  { title: 'Validating explanations', description: 'Checking local fit quality and prediction fidelity returned by the backend.', status: 'pending' },
  { title: 'Finalizing results', description: 'Preparing the explanation summaries and contribution visualizations.', status: 'pending' },
]

function success(result?: ModelResult): result is { class_name: string; probabilities?: Probabilities } {
  return Boolean(result && !('error' in result))
}

function Probabilities({ values }: { values?: Probabilities }) {
  if (!values || !Object.keys(values).length) return <p className="muted small">Confidence scores were not returned.</p>
  return <div className="probability-list">{Object.entries(values).sort((a, b) => b[1] - a[1]).map(([label, raw]) => {
    const value = Math.max(0, Math.min(1, Number(raw) || 0))
    return <div className="probability-row" key={label}>
      <div className="probability-meta"><span>{label}</span><b>{Math.round(value * 100)}%</b></div>
      <div className="meter"><span className={'meter-fill ' + (COLORS[label] || 'blue')} style={{ width: (value * 100) + '%' }} /></div>
    </div>
  })}</div>
}

function ResultCard({ model, result, available }: { model: ModelKey; result?: ModelResult; available: boolean }) {
  if (!available) return <article className="result-card"><div className="result-card-top"><span className="eyebrow">{NAMES[model]}</span><span className="state-pill">Unavailable</span></div><p className="small muted">This model is not loaded by the backend.</p></article>
  if (!success(result)) return <article className="result-card"><div className="result-card-top"><span className="eyebrow">{NAMES[model]}</span><span className="state-pill state-error">Error</span></div><p className="small muted">{result?.error || 'No result returned.'}</p></article>
  return <article className="result-card">
    <div className="result-card-top"><span className="eyebrow">{NAMES[model]}</span><span className="state-pill state-good">Complete</span></div>
    <div className="prediction-value"><span className={'class-dot ' + (COLORS[result.class_name] || 'blue')} /><div><span className="field-label">Predicted class</span><strong>{result.class_name}</strong></div></div>
    <div className="result-divider" /><Probabilities values={result.probabilities} />
  </article>
}

function PredictionConsensus({ probabilities }: { probabilities?: Probabilities }) {
  const data = Object.entries(probabilities || {}).map(([name, raw]) => ({
    name,
    value: Math.max(0, Math.min(1, Number(raw) || 0)),
  })).filter((entry) => entry.value > 0)
  const total = data.reduce((sum, entry) => sum + entry.value, 0)
  if (!data.length) return null
  const dominant = [...data].sort((a, b) => b.value - a.value)[0]
  const dominantPercent = (dominant.value / total * 100).toFixed(1)
  return <section className="consensus-chart" aria-label="Model prediction consensus">
    <div className="consensus-copy"><span className="eyebrow">AVERAGE CLASS PROBABILITIES</span><h3>Overall prediction distribution</h3><p>Mean probability returned across the selected models.</p></div>
    <div className="consensus-pie"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius="52%" outerRadius="83%" paddingAngle={data.length > 1 ? 3 : 0} stroke="none">{data.map((entry) => <Cell key={entry.name} fill={CHART_COLORS[entry.name] || '#6b9daf'} />)}</Pie><Tooltip formatter={(value, name) => [`${(Number(value) / total * 100).toFixed(1)}%`, String(name)]} contentStyle={{ border: '1px solid #334650', borderRadius: 8, color: '#ffffff', background: '#172630', fontSize: 12 }} itemStyle={{ color: '#ffffff' }} labelStyle={{ color: '#ffffff' }} /></PieChart></ResponsiveContainer><span className="consensus-total"><b>{dominant.name}</b><small>{dominantPercent}%</small></span></div>
    <div className="consensus-legend">{data.map((entry) => <div className="consensus-legend-item" key={entry.name}><span><i style={{ background: CHART_COLORS[entry.name] || '#6b9daf' }} />{entry.name}</span><b>{(entry.value / total * 100).toFixed(1)}%</b></div>)}</div>
  </section>
}

function ExplainMethod({ title, model, data, onRetry, retrying }: { title: 'LIME' | 'SHAP'; model: ModelKey; data?: Explanation; onRetry: () => void; retrying: boolean }) {
  const groups = data?.groups || []
  const positive = groups.filter((item) => item.value > 0).sort((a, b) => b.value - a.value)
  const negative = groups.filter((item) => item.value < 0).sort((a, b) => a.value - b.value)
  const scale = Math.max(0.000000000001, ...groups.map((item) => Math.abs(item.value)))
  let unavailable = data?.message || 'No validated explanation was returned for this method.'
  if (title === 'SHAP' && model === 'svm') unavailable = data?.message || 'Full-feature KernelSHAP is impractical, and no reduced explanation has passed per-image validation.'
  if (title === 'SHAP' && model === 'knn') unavailable = data?.message || 'KNN SHAP is disabled because the available approximation did not reliably reproduce model predictions.'
  const badge = data?.available ? 'Available' : (title === 'LIME' && data?.status === 'low_fidelity') || data?.status === 'not_supported' ? 'Skipped' : data?.status === 'failed' ? 'Failed' : data?.status === 'low_fidelity' ? 'Unreliable' : 'Unavailable'
  return <section className="method-panel">
    <div className="method-heading"><div><span className="eyebrow">{title}</span><h4>{title === 'LIME' ? 'Local feature contribution' : 'Feature contribution'}</h4></div><div className="method-actions"><span className={'state-pill ' + (data?.available ? 'state-good' : data?.status === 'failed' ? 'state-error' : '')}>{badge}</span>{data?.status === 'failed' && <button className="retry-button" disabled={retrying} onClick={onRetry}>{retrying ? 'Retrying…' : 'Retry'}</button>}</div></div>
    {title === 'LIME' && typeof data?.fidelity === 'number' ? <div className="quality-row lime-quality-row"><span>Local fit quality</span><b>{data.fidelity >= 0.7 ? 'Good' : 'Limited'} · R² {data.fidelity.toFixed(3)}</b></div> : null}
    {!data?.available ? <p className="method-unavailable">{unavailable}</p> : <>
      <p className="method-summary">The {NAMES[model]} prediction for <b>{data.predicted_class || 'this image'}</b> reflects the feature contributions below. These describe model behavior, not a clinical finding.</p>
      {title === 'SHAP' && data.additivity_validated ? <div className="quality-row"><span>Validation</span><b>Matched predicted class probability</b></div> : null}
    </>}
    {data?.available && <>
      <div className="contribution-columns">{[{ label: 'Supports prediction', rows: positive, positive: true }, { label: 'Opposes prediction', rows: negative, positive: false }].map((column) => <div className="contribution-column" key={column.label}>
        <h5>{column.label}</h5>{column.rows.length ? column.rows.map((item) => <div className="contribution-item" key={item.group}>
          <div className="contribution-label"><b>{item.group.split(' (')[0]}</b><span>{item.description}</span></div>
          <div className="contribution-track"><span className={column.positive ? 'contribution-support' : 'contribution-opposition'} style={{ width: Math.max(3, Math.abs(item.value) / scale * 100) + '%' }} /></div>
        </div>) : <p className="muted small">No group contribution in this direction.</p>}
      </div>)}</div>
    </>}
  </section>
}

export default function App() {
  const [page, setPage] = useState<Section>('overview')
  const [backend, setBackend] = useState<boolean | null>(null)
  const [model, setModel] = useState<ModelSelect>('all')
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [predicting, setPredicting] = useState(false)
  const [explaining, setExplaining] = useState(false)
  const [status, setStatus] = useState<{ kind: string; text: string }>({ kind: '', text: '' })
  const [explanationStatus, setExplanationStatus] = useState('')
  const [payload, setPayload] = useState<PredictResponse | null>(null)
  const [explanations, setExplanations] = useState<ExplainResponse['explanations']>({})
  const [progressSteps, setProgressSteps] = useState<ProgressStep[]>(INITIAL_STEPS)
  const [progressLabel, setProgressLabel] = useState('')
  const [retrying, setRetrying] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetch(API_BASE + '/health').then((res) => res.ok ? res.json() : Promise.reject())
      .then(() => { if (!cancelled) setBackend(true) }).catch(() => { if (!cancelled) setBackend(false) })
    return () => { cancelled = true }
  }, [])
  useEffect(() => {
    if (!file) { setPreview(null); return }
    const url = URL.createObjectURL(file); setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function chooseFile(next?: File) {
    if (!next || explaining || predicting) return
    if (!['image/png', 'image/jpeg'].includes(next.type)) { setStatus({ kind: 'bad', text: 'Choose a PNG or JPEG image.' }); return }
    if (next.size > 10 * 1024 * 1024) { setStatus({ kind: 'bad', text: 'Image must be 10 MB or smaller.' }); return }
    setFile(next); setPayload(null); setExplanations({}); setExplanationStatus(''); setStatus({ kind: '', text: '' })
  }
  function onFile(event: ChangeEvent<HTMLInputElement>) { chooseFile(event.target.files?.[0]) }
  function onDrop(event: DragEvent<HTMLDivElement>) { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files?.[0]) }

  async function predict() {
    if (!file || predicting) return
    setPredicting(true); setPayload(null); setExplanations({}); setExplanationStatus(''); setStatus({ kind: '', text: 'Classifying image…' })
    try {
      const body = new FormData(); body.append('file', file); body.append('model', model)
      const response = await fetch(API_BASE + '/predict', { method: 'POST', body })
      const data = await response.json() as PredictResponse & { error?: string }
      if (!response.ok) throw new Error(data.error || 'Prediction failed.')
      setPayload(data); setStatus({ kind: 'good', text: 'Analysis complete.' })
    } catch (error) { setStatus({ kind: 'bad', text: error instanceof Error ? error.message : 'Prediction failed.' }) }
    finally { setPredicting(false) }
  }
  function updateStep(index: number, status: StepStatus) {
    setProgressSteps((current) => current.map((step, stepIndex) => stepIndex === index ? { ...step, status } : step))
  }
  function mergeMethod(modelKey: ModelKey, method: 'lime' | 'shap', data: Explanation) {
    setExplanations((current) => ({
      ...current,
      [modelKey]: { ...current?.[modelKey], [method]: data },
    }))
  }

  async function generateOne(modelKey: ModelKey, method: 'lime' | 'shap') {
    if (!payload?.prediction_context) throw new Error('Prediction data is unavailable. Run prediction again.')
    setProgressLabel(method === 'shap' && modelKey !== 'rf'
      ? 'Confirming SHAP is skipped for ' + NAMES[modelKey]
      : 'Generating ' + method.toUpperCase() + ' for ' + NAMES[modelKey])
    const response = await fetch(API_BASE + '/explain/method', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prediction_context: payload.prediction_context, model: modelKey, method }),
    })
    const data = await response.json() as { explanation?: Explanation; error?: string }
    if (!response.ok || !data.explanation) throw new Error(data.error || method.toUpperCase() + ' generation failed.')
    mergeMethod(modelKey, method, data.explanation)
    return data.explanation
  }

  async function explain() {
    if (!payload?.prediction_context || explaining || successes.length === 0) return
    setPage('explain')
    setExplaining(true)
    setExplanations({})
    setExplanationStatus('')
    setProgressSteps(INITIAL_STEPS.map((step) => ({ ...step })))
    updateStep(0, 'active')
    setProgressLabel('Checking the saved prediction context')
    let limeFailed = false
    let shapFailed = false
    try {
      const prepareResponse = await fetch(API_BASE + '/explain/prepare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prediction_context: payload.prediction_context }),
      })
      const prepared = await prepareResponse.json() as { selected_models?: ModelKey[]; supported_methods?: Partial<Record<ModelKey, { lime: boolean; shap: boolean }>>; error?: string }
      if (!prepareResponse.ok || !prepared.selected_models?.length) throw new Error(prepared.error || 'No selected model prediction is available to explain.')
      updateStep(0, 'completed')
      updateStep(1, 'completed')

      updateStep(2, 'active')
      for (const key of prepared.selected_models) {
        try {
          const result = await generateOne(key, 'lime')
          if (result.status === 'failed') limeFailed = true
        } catch {
          limeFailed = true
          mergeMethod(key, 'lime', { available: false, status: 'failed', message: 'LIME could not be generated. Retry this method.' })
        }
      }
      updateStep(2, limeFailed ? 'failed' : 'completed')

      const hasSupportedShap = prepared.selected_models.some((key) => prepared.supported_methods?.[key]?.shap)
      updateStep(3, hasSupportedShap ? 'active' : 'skipped')
      for (const key of prepared.selected_models) {
        try {
          const result = await generateOne(key, 'shap')
          if (key === 'rf' && result.status === 'failed') shapFailed = true
        } catch {
          if (key === 'rf') {
            shapFailed = true
            mergeMethod(key, 'shap', { available: false, status: 'failed', message: 'Random Forest TreeSHAP could not be generated. Retry this method.' })
          }
        }
      }
      if (hasSupportedShap) {
        updateStep(3, shapFailed ? 'failed' : 'completed')
      }

      setProgressLabel('Reviewing returned fidelity and validation statuses')
      updateStep(4, 'active')
      updateStep(4, 'completed')
      setProgressLabel('Preparing model explanation summaries')
      updateStep(5, 'active')
      updateStep(5, 'completed')
      setExplanationStatus(limeFailed || shapFailed ? 'Some methods need attention; failed methods can be retried below.' : 'Explanation generation complete.')
      setProgressLabel('')
    } catch (error) {
      updateStep(0, 'failed')
      setExplanationStatus(error instanceof Error ? error.message : 'Could not prepare explanations.')
      setProgressLabel('')
    } finally {
      setExplaining(false)
    }
  }

  async function retryMethod(modelKey: ModelKey, method: 'lime' | 'shap') {
    const retryKey = modelKey + ':' + method
    if (retrying) return
    setRetrying(retryKey)
    try {
      const result = await generateOne(modelKey, method)
      if (result.status === 'failed') {
        setExplanationStatus(method.toUpperCase() + ' could not be validated. You can retry it again.')
      } else {
        if (method === 'shap' && modelKey === 'rf') updateStep(3, 'completed')
        if (method === 'lime') {
          const allLimeReturned = successes.every((key) => {
            const current = key === modelKey ? result : explanations?.[key]?.lime
            return Boolean(current && current.status !== 'failed')
          })
          if (allLimeReturned) updateStep(2, 'completed')
        }
        setExplanationStatus(method.toUpperCase() + ' retry complete.')
      }
    } catch (error) {
      setExplanationStatus(error instanceof Error ? error.message : method.toUpperCase() + ' retry failed.')
    } finally {
      setProgressLabel('')
      setRetrying(null)
    }
  }

  const available = payload?.available_models || []
  const results = payload?.results || {}
  const selected = MODELS.filter((key) => results[key])
  const successes = selected.filter((key) => success(results[key]))
  const activeProgressIndex = progressSteps.findIndex((step) => step.status === 'active')
  const currentProgressStep = progressSteps[activeProgressIndex]
  const completedProgressSteps = progressSteps.filter((step) => step.status === 'completed' || step.status === 'skipped').length
  const progressStageNumber = activeProgressIndex >= 0 ? activeProgressIndex + 1 : Math.min(6, completedProgressSteps + 1)
  const aggregate = payload?.feature_insights?.average_probabilities
  const aggregateClass = aggregate ? Object.entries(aggregate).sort((a, b) => b[1] - a[1])[0]?.[0] : null
  const navItems: [Section, string, string][] = [['overview', 'Overview', '⌂'], ['analysis', 'Prediction', '＋'], ['explain', 'Explainability', '◉'], ['models', 'Model information', '◫']]
  function navigate(id: Section) {
    if (id === 'explain' && payload) {
      if (!Object.keys(explanations || {}).length) { void explain(); return }
      setPage('explain')
      return
    }
    setPage(id)
  }
  return <div className="app-frame">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark">✳</span><div><strong>Clarity</strong><small>Imaging intelligence</small></div></div>
      <div className="side-caption">WORKSPACE</div>
      <nav className="side-nav" aria-label="Main navigation">{navItems.map(([id, label, icon]) => <button key={id} className={'nav-item ' + (page === id ? 'active' : '')} onClick={() => navigate(id)}><span className="nav-icon">{icon}</span>{label}</button>)}</nav>
      <div className="sidebar-bottom"><div className="backend-indicator"><span className={'health-dot ' + (backend ? 'online' : backend === false ? 'offline' : '')} /><div><b>{backend ? 'Backend connected' : backend === false ? 'Backend offline' : 'Checking backend'}</b><small>{backend ? 'Ready for analysis' : backend === false ? 'Check local service' : 'Connecting…'}</small></div></div><div className="sidebar-disclaimer">For research and educational use. Not a clinical diagnostic system.</div></div>
    </aside>
    <main className="main-area">
      <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> {page === 'overview' ? 'Overview' : page === 'analysis' ? 'Prediction' : page === 'explain' ? 'Explainability' : 'Model information'}</div><div className="topbar-meta"><span className="secure-label"><i /> Local analysis workspace</span></div></header>
      <div className="page-content">
        {page === 'overview' ? <>
          <section className="welcome-row"><div><span className="eyebrow">IMAGING RESEARCH WORKSPACE</span><h1>Ready to review an X-ray?</h1><p>Explore model predictions and the extracted patterns that shaped them.</p></div><button className="button-primary" onClick={() => setPage('analysis')}>＋ <span>Start new analysis</span></button></section>
          <section className="overview-grid"><article className="feature-banner"><div className="banner-copy"><span className="banner-tag">AI-ASSISTED REVIEW</span><h2>Understand each prediction,<br />one image at a time.</h2><p>Compare three machine learning models and request a per-image explanation when you’re ready.</p><button className="button-light" onClick={() => setPage('analysis')}>Open analysis workspace <span>→</span></button></div><div className="banner-art" aria-hidden="true"><div className="scan-orbit orbit-one" /><div className="scan-orbit orbit-two" /><div className="scan-emblem">✳</div><span className="art-caption">IMAGE · FEATURES · INSIGHT</span></div></article>
            <article className="summary-tile"><span className="tile-icon">✳</span><span className="eyebrow">CLASSIFICATION MODELS</span><strong>03</strong><p>Existing model options</p><div className="tile-models">{MODELS.map((key) => <span className="model-chip" key={key}>{NAMES[key]}</span>)}</div></article></section>
          <section className="overview-lower"><div className="section-heading"><div><span className="eyebrow">WORKFLOW</span><h2>A clear, two-step review</h2></div></div><div className="workflow-grid"><article className="workflow-step"><span className="step-number">01</span><div><h3>Predict</h3><p>Upload a chest X-ray, select one or more classifiers, and review returned class predictions and confidence scores.</p></div><span className="step-arrow">→</span></article><article className="workflow-step"><span className="step-number">02</span><div><h3>Explain</h3><p>Generate LIME and supported SHAP explanations separately. Unreliable or unavailable methods are identified.</p></div><span className="step-arrow">↗</span></article></div>
            <div className="category-strip"><div><span className="eyebrow">CLASSIFICATION CATEGORIES</span><p>Output labels supported by this project</p></div><div className="category-list"><span><i className="dot teal" />Normal</span><span><i className="dot amber" />Pneumonia</span><span><i className="dot rose" />COVID</span></div></div></section>
        </> : null}

        {page === 'analysis' ? <>
          <section className="page-heading"><div><span className="eyebrow">ANALYSIS WORKSPACE</span><h1>New X-ray analysis</h1><p>Upload an image and select the models you want to compare.</p></div><span className={'connection-chip ' + (backend ? 'connected' : '')}><i />{backend ? 'Backend ready' : backend === false ? 'Backend unavailable' : 'Checking connection'}</span></section>
          <div className="analysis-layout">
            <section className="work-panel"><div className="panel-title"><span className="panel-step">1</span><div><h2>Image and model selection</h2><p>Image files are processed by the connected local backend.</p></div></div>
              <div className={'drop-zone ' + (dragging ? 'dragging' : '') + (file ? ' has-file' : '')} onDragOver={(event) => { event.preventDefault(); if (!explaining && !predicting) setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
                {preview ? <div className="preview-shell"><img src={preview} alt="Selected chest X-ray preview" /><button className="replace-image" onClick={() => document.getElementById('image-file')?.click()}>Replace image</button></div> : <><span className="upload-icon">↑</span><h3>Drop an X-ray image here</h3><p>or select a file from your device</p><label htmlFor="image-file" className="button-secondary">Browse images</label></>}
                <input id="image-file" type="file" accept="image/png,image/jpeg" onChange={onFile} />
              </div>
              <div className="file-support"><span>PNG or JPEG</span><span>Maximum size: 10 MB</span></div>
              {file ? <div className="selected-file"><span className="file-symbol">▧</span><div><b>{file.name}</b><small>{(file.size / (1024 * 1024)).toFixed(2)} MB · Ready to analyze</small></div><button aria-label="Remove image" className="remove-file" disabled={explaining || predicting} onClick={() => { setFile(null); setPayload(null); setExplanations({}) }}>×</button></div> : null}
              <div className="form-divider" /><label htmlFor="model-select" className="form-label">Classification model</label><p className="form-help">Select an individual model or compare all available models.</p>
              <select id="model-select" disabled={explaining || predicting} value={model} onChange={(event) => { setModel(event.target.value as ModelSelect); setPayload(null); setExplanations({}) }} className="model-select"><option value="all">All available models</option><option value="svm">SVM</option><option value="rf">Random Forest</option><option value="knn">KNN</option></select>
              <div className="model-choice-list">{MODELS.map((key) => <div className="model-choice" key={key}><span className={'model-choice-check ' + (model === key || model === 'all' ? 'checked' : '')}>{model === key || model === 'all' ? '✓' : ''}</span><span><b>{NAMES[key]}</b><small>{key === 'svm' ? 'Support vector classification' : key === 'rf' ? 'Ensemble decision trees' : 'Nearest-neighbor classification'}</small></span><i className={'availability-dot ' + (available.includes(key) ? 'ready' : '')} /></div>)}</div>
              <button className="button-primary predict-button" disabled={!file || predicting || explaining} onClick={predict}>{predicting ? <><span className="spinner" /> Classifying image…</> : <>Run prediction <span>→</span></>}</button>
              {status.text ? <div className={'inline-status ' + status.kind}>{status.text}</div> : null}
              <p className="process-note">Prediction does not run LIME or SHAP. Explanations are generated separately on request.</p>
            </section>
            <section className="work-panel results-panel">
              <div className="panel-title">
                <span className="panel-step">2</span>
                <div><h2>Prediction results</h2><p>{payload ? 'Model outputs for the selected image.' : 'Results appear here after prediction.'}</p></div>
              </div>
              {!payload && <div className="results-empty"><span className="empty-image-icon">⌕</span><h3>Awaiting image analysis</h3><p>Upload an image, choose your model, and run a prediction to see results.</p><div className="empty-categories"><span>COVID</span><span>Normal</span><span>Pneumonia</span></div></div>}
              {payload ? <div className="results-content">
                <div className="result-overview"><div><span className="eyebrow">{successes.length === 1 ? 'MODEL PREDICTION' : 'MODEL COMPARISON'}</span><h3>{aggregateClass ? 'Overall result: ' + aggregateClass : successes.length + ' models returned a prediction'}</h3><p>Only backend-returned values are shown.</p></div>{file && <span className="analysed-file">▧ {file.name}</span>}</div>
                {aggregate ? <div className="aggregate-panel"><div><span className="field-label">Average returned probabilities</span><b>{aggregateClass || '—'}</b></div><Probabilities values={aggregate} /></div> : null}
                <div className="result-card-grid">{selected.map((key) => <ResultCard key={key} model={key} result={results[key]} available={available.includes(key)} />)}</div>
                <PredictionConsensus probabilities={aggregate} />
                <div className="explain-section">
                  <div className="explain-section-heading"><div><span className="eyebrow">MODEL INTERPRETATION</span><h3>Ready to explain these predictions?</h3><p>Explanations run on a separate page and do not alter the model outputs.</p></div><button className="button-primary" disabled={explaining || successes.length === 0} onClick={explain}>Generate Explanation <span>→</span></button></div>
                </div>
              </div> : null}
            </section>
          </div>
        </> : null}

        {page === 'explain' ? <>
          <section className="page-heading explain-page-heading">
            <div><span className="eyebrow">INDIVIDUAL IMAGE REVIEW</span><h1>Model Explainability</h1><p>LIME and supported SHAP methods help interpret how selected models arrived at their predictions.</p></div>
            <button className="button-secondary" onClick={() => setPage('analysis')}>← Back to Prediction</button>
          </section>
          {!payload ? <section className="explain-empty"><h2>Prediction data is unavailable</h2><p>Run a prediction first. The explanation page uses its saved image context and cached features.</p><button className="button-primary" onClick={() => setPage('analysis')}>Go to Prediction</button></section> : <>
            <section className="explain-summary">
              <div className="summary-image">{preview ? <img src={preview} alt="X-ray selected for explanation" /> : <span>Image preview unavailable</span>}</div>
              <div className="summary-details"><span className="eyebrow">CURRENT PREDICTION</span><h2>{file?.name || 'Uploaded X-ray'}</h2><p>The saved feature vector from prediction is reused. The image is not uploaded or preprocessed again.</p>
                <div className="summary-predictions">{selected.map((key) => <div className="summary-prediction" key={key}><span>{NAMES[key]}</span><b>{success(results[key]) ? results[key].class_name : 'Unavailable'}</b></div>)}</div>
              </div>
            </section>
            {explaining && <section className="generation-stage" aria-live="polite">
              <div className="generation-spinner"><span /></div>
              <span className="generation-kicker">EXPLANATION GENERATION</span>
              <h2>{progressLabel || currentProgressStep?.title || 'Preparing analysis'}</h2>
              <p>{currentProgressStep?.description || 'Using the saved prediction context and cached image features.'}</p>
              <div className="generation-stage-meta"><span>Stage {progressStageNumber} of 6</span><span>{completedProgressSteps} complete</span></div>
              <div className="generation-stage-track" role="progressbar" aria-label="Explanation generation stages" aria-valuemin={0} aria-valuemax={6} aria-valuenow={completedProgressSteps}>
                {progressSteps.map((step) => <span key={step.title} className={'stage-segment ' + step.status} title={step.title + ': ' + step.status} />)}
              </div>
            </section>}
            {!explaining && Object.keys(explanations || {}).length > 0 && <section className="explain-results-view completed-view">
              <div className="completed-heading"><div><span className="eyebrow">COMPLETED ANALYSIS</span><h2>Per-model explanations</h2><p>{explanationStatus || 'Review the validated feature-group contributions for each selected model.'}</p></div><button className="button-secondary" onClick={explain}>Generate again</button></div>
              <div className="explanation-cards">{MODELS.filter((key) => explanations?.[key]).map((key) => <article className="explanation-card" key={key}>
                <div className={'explanation-card-title model-accent-' + key}><span className="model-monogram">{key.toUpperCase()}</span><div><span className="eyebrow">MODEL EXPLANATION</span><h3>{NAMES[key]}</h3></div></div>
                <ExplainMethod model={key} title="LIME" data={explanations?.[key]?.lime} onRetry={() => void retryMethod(key, 'lime')} retrying={retrying === key + ':lime'} />
                <ExplainMethod model={key} title="SHAP" data={explanations?.[key]?.shap} onRetry={() => void retryMethod(key, 'shap')} retrying={retrying === key + ':shap'} />
              </article>)}</div>
            </section>}
            {!explaining && Object.keys(explanations || {}).length === 0 && explanationStatus && <section className="generation-error">
              <span className="error-emblem">!</span><div><h2>Explanation generation needs attention</h2><p>{explanationStatus}</p><button className="button-primary" onClick={explain}>Retry explanation generation</button></div>
            </section>}
          </>}
        </> : null}

        {page === 'models' ? <>
          <section className="page-heading"><div><span className="eyebrow">PROJECT REFERENCE</span><h1>About the models</h1><p>A guide to the methods used in this educational imaging project.</p></div></section>
          <section className="about-intro"><span className="about-mark">i</span><div><h2>Research prototype</h2><p>This application demonstrates classical machine learning on chest X-ray images. Outputs are not clinically validated and must not be used to diagnose, treat, or rule out disease. Feature groups summarize model inputs; they do not identify exact lung regions or prove disease. For educational and research use only.</p></div></section>
          <div className="about-grid"><article className="about-card"><span className="about-index">01</span><span className="eyebrow">FEATURE EXTRACTION</span><h2>Image patterns</h2><p>Three engineered feature families summarize texture and visual structure.</p><div className="about-feature"><b>GLCM</b><span>Texture characteristics and intensity relationships.</span></div><div className="about-feature"><b>LBP</b><span>Local texture patterns in neighboring pixels.</span></div><div className="about-feature"><b>HOG</b><span>Shape, gradient, and edge patterns.</span></div></article>
            <article className="about-card"><span className="about-index">02</span><span className="eyebrow">CLASSIFIERS</span><h2>Three model approaches</h2><p>Each classifier uses the existing feature representation and saved model.</p>{MODELS.map((key) => <div className="about-feature" key={key}><b>{NAMES[key]}</b><span>{key === 'svm' ? 'Finds separating boundaries between learned classes.' : key === 'rf' ? 'Combines decisions from an ensemble of trees.' : 'Compares the image with nearby examples in feature space.'}</span></div>)}</article>
            <article className="about-card"><span className="about-index">03</span><span className="eyebrow">EXPLAINABILITY</span><h2>Model behavior</h2><p>LIME and supported SHAP methods describe how model inputs contributed to an individual output, not clinical findings.</p><div className="about-feature"><b>LIME</b><span>Local surrogate explanation with its fit quality.</span></div><div className="about-feature"><b>TreeSHAP</b><span>Random Forest explanation when validation passes.</span></div></article></div>
          <div className="about-footer-note"><span>CLASSIFICATION CATEGORIES</span><p>COVID · Normal · Pneumonia</p></div>
        </> : null}
        <footer className="page-footer"><span>Clarity · Imaging intelligence</span><span>Educational research prototype · Not for clinical use</span></footer>
      </div>
    </main>
  </div>
}
