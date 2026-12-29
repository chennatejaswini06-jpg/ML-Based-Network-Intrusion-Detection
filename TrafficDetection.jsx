import React, { useRef, useState } from 'react'
import { CheckCircle2, Download, FileSpreadsheet, Loader2, ShieldAlert, UploadCloud, X } from 'lucide-react'
import { apiError, downloadPredictionsUrl, predictCsv } from '../services/api'
import { Badge, Card, ErrorState, StatCard } from '../components/UI'
import PredictionTable from '../components/PredictionTable'

export default function TrafficDetection({ onPredictionComplete }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState([])
  const [validation, setValidation] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)
  const [drag, setDrag] = useState(false)
  const inputRef = useRef(null)

  const handleFile = async (candidate) => {
    if (!candidate) return
    setError(null)
    setResult(null)
    setValidation(null)
    setFile(candidate)
    try {
      const text = await candidate.text()
      const lines = text.split(/\r?\n/).filter(Boolean)
      const headers = lines[0].split(',').map((s) => s.trim().replace(/^"|"$/g, ''))
      const rows = lines.slice(1, 7).map((line) => line.split(',').map((s) => s.trim()))
      setPreview(rows.map((cells) => Object.fromEntries(headers.map((h, i) => [h, cells[i] ?? '']))))
    } catch {
      setPreview([])
    }
  }

  const runDetection = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const data = await predictCsv(file)
      setResult(data)
      setValidation(data.validation)
      if (onPredictionComplete) onPredictionComplete()
    } catch (err) {
      setError(apiError(err))
    } finally {
      setLoading(false)
    }
  }

  const clear = () => {
    setFile(null)
    setPreview([])
    setValidation(null)
    setResult(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  const summary = result?.summary

  return (
    <div className="space-y-6">
      <Card title="Upload Network Traffic CSV" subtitle="Provide processed records containing the exact 18 model input features in train.py order">
        <div
          onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files?.[0]) }}
          onClick={() => inputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
            drag ? 'border-cyan-400 bg-cyan-500/10' : 'border-slate-700 bg-navy-900/60 hover:border-cyan-500/60'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
          <UploadCloud className="h-9 w-9 text-cyan-400" />
          <p className="mt-3 text-sm font-medium text-white">Drag and drop a CSV file here, or click to browse</p>
          <p className="mt-1 text-xs text-slate-400">Processed format · 18 model features · max 50,000 rows per upload</p>
        </div>

        {file && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-700/60 bg-navy-900 px-4 py-3">
            <div className="flex items-center gap-3">
              <FileSpreadsheet className="h-5 w-5 text-cyan-400" />
              <div>
                <p className="text-sm font-medium text-white">{file.name}</p>
                <p className="text-xs text-slate-400">{(file.size / 1024).toFixed(1)} KB · {validation ? `${validation.rows.toLocaleString()} records` : 'preview below'}</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button className="btn-primary" onClick={runDetection} disabled={loading}>
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldAlert className="h-4 w-4" />}
                {loading ? 'Detecting Attacks…' : 'Detect Attacks'}
              </button>
              <button className="btn-secondary" onClick={clear} disabled={loading} aria-label="Remove file">
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>
        )}

        {validation && (
          <div className="mt-4 flex flex-wrap items-center gap-2 text-xs">
            <Badge tone="green"><CheckCircle2 className="mr-1 inline h-3 w-3" /> Required columns validated</Badge>
            <Badge tone="cyan">{validation.features_used.length} features in exact order</Badge>
            {validation.ignored_columns.length > 0 && <Badge tone="purple">{validation.ignored_columns.length} extra/metadata columns ignored</Badge>}
            {validation.sanitized_values > 0 && <Badge tone="orange">{validation.sanitized_values} NaN/inf values safely sanitized</Badge>}
          </div>
        )}

        {error && <div className="mt-4"><ErrorState message={error} /></div>}
      </Card>

      {preview.length > 0 && (
        <Card title="Uploaded Dataset Preview" subtitle="First 6 rows of the uploaded CSV">
          <div className="overflow-x-auto rounded-lg border border-slate-700/50">
            <table className="w-full min-w-[900px] border-collapse">
              <thead>
                <tr>{Object.keys(preview[0]).map((h) => <th key={h} className="table-th">{h}</th>)}</tr>
              </thead>
              <tbody>
                {preview.map((row, i) => (
                  <tr key={i}>{Object.keys(preview[0]).map((h) => <td key={h} className="table-td font-mono text-xs">{row[h]}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {summary && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
            <StatCard label="Records Processed" value={summary.total_records} tone="blue" />
            <StatCard label="Normal Traffic" value={summary.normal_traffic} tone="green" />
            <StatCard label="Malicious Traffic" value={summary.malicious_traffic} tone="red" />
            <StatCard label="Anomalies (Isolation Forest)" value={summary.detected_anomalies} tone="purple" />
            <StatCard label="Alerts Generated" value={summary.high_risk_alerts} tone="orange" />
          </div>

          <Card
            title="Attack Detection Results"
            subtitle={`Primary classifier: ${summary.primary_model} (${summary.primary_basis}) · Inference ${summary.inference_seconds}s`}
            action={
              <a className="btn-secondary" href={downloadPredictionsUrl()} download>
                <Download className="h-4 w-4" /> Download Results CSV
              </a>
            }
          >
            <PredictionTable records={result.records || []} />
          </Card>
        </>
      )}
    </div>
  )
}
