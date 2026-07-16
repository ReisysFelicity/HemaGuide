import { GlassCard } from '../layout/GlassCard';
import type { Config } from '../../types/agent';

interface ConfigPanelProps {
  config: Config;
  onConfigChange: (config: Config) => void;
  disabled: boolean;
  models: string[];
}

export function ConfigPanel({ config, onConfigChange, disabled, models }: ConfigPanelProps) {
  const hasModels = models.length > 0;
  return (
    <GlassCard className="p-5" hover={false}>
      <h3 className="text-base font-medium text-slate-800 mb-4 flex items-center gap-2">
        <svg className="w-5 h-5 text-hemaguide-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
            d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z"
          />
        </svg>
        Local Models
      </h3>

      <div className="space-y-4">
        {/* Model Selection */}
        <div>
          <label className="block text-sm text-slate-500 mb-2">Model</label>
          <select
            value={config.decisionModel}
            onChange={e => onConfigChange({ ...config, decisionModel: e.target.value })}
            disabled={disabled || !hasModels}
            className={`glass-select ${disabled || !hasModels ? 'opacity-50 cursor-not-allowed' : ''}`}
          >
            {hasModels ? (
              models.map(model => (
                <option key={model} value={model} className="bg-white text-slate-900">
                  {model}
                </option>
              ))
            ) : (
              <option value="" className="bg-white text-slate-900">
                Keine Modelle gefunden
              </option>
            )}
          </select>
        </div>

        {/* Info text */}
        <p className="text-xs text-slate-400 pt-2">
          {hasModels
            ? `${models.length} lokale Modelle (Ollama localhost:11434)`
            : 'Ollama nicht erreichbar — bitte starten (localhost:11434)'}
        </p>
      </div>
    </GlassCard>
  );
}
