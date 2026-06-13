import React, { useState } from 'react'

const API_URL = 'http://127.0.0.1:8000/predict'

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  const onSelectFile = (e) => {
    setResult(null)
    setError('')
    const f = e.target.files?.[0]
    if (!f) {
      setFile(null)
      setPreview('')
      return
    }
    setFile(f)
    const url = URL.createObjectURL(f)
    setPreview(url)
  }

  const onUpload = async () => {
    if (!file) return
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch(API_URL, { method: 'POST', body: form })
      if (!res.ok) {
        const t = await res.text()
        throw new Error(t || `HTTP ${res.status}`)
      }
      const data = await res.json()
      setResult(data)
    } catch (err) {
      setError(err?.message || 'Upload failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <header className="hero">
        <h1>Civic Classifier</h1>
        <p>Select a photo and classify which department it relates to.</p>
      </header>

      <div className="card">
        <div className="uploader">
          <label className="file-picker">
            <input type="file" accept="image/*" onChange={onSelectFile} />
            <span>Select image</span>
          </label>
          <button className="btn primary" onClick={onUpload} disabled={!file || loading}>
            {loading ? 'Classifying…' : 'Upload & Classify'}
          </button>
        </div>

        {preview && (
          <div className="preview">
            <img src={preview} alt="preview" />
          </div>
        )}

        {error && <div className="alert error">{error}</div>}

        {result && (
          <div className="result">
            <div className="badge">
              Department: <strong>{(result.label || '').charAt(0).toUpperCase() + (result.label || '').slice(1)} department</strong>
            </div>
            <div className="confidence">Confidence: {(result.confidence * 100).toFixed(2)}%</div>
          </div>
        )}
      </div>

      <footer className="footer">Powered by FastAPI + PyTorch + React</footer>
    </div>
  )
}
