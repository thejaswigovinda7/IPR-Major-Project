// Request payload sent to the FastAPI backend POST /api/analyze/trademark
export interface TrademarkAnalysisRequest {
  trademark_name: string;
  description: string;
  nice_class: string;
}

// Form-field shape used by the UI; converted to TrademarkAnalysisRequest before send.
export interface TrademarkFormValues {
  name: string;
  goodsServices: string;
  niceClass: number;
}

export type RiskLabel = 'Low' | 'Medium' | 'High';

// A single similarity result returned by the backend. Every field except
// `description` is guaranteed by the current backend contract.
export interface TrademarkResult {
  trademark_name: string;
  status: string;
  nice_class: string | number;
  description?: string;
  name_tfidf_similarity: number;
  name_semantic_similarity: number;
  name_fuzzy_similarity: number;
  name_phonetic_similarity: number;
  name_similarity: number;
  service_similarity: number;
  class_match: string;
  combined_score: number;
  risk_label: RiskLabel;
  ml_confidence: number;
}

// Full response envelope returned by POST /api/analyze/trademark
export interface TrademarkAnalysisResponse {
  source: string;
  count: number;
  query: {
    trademark_name?: string;
    description?: string;
    nice_class?: string | number;
    [k: string]: unknown;
  };
  results: TrademarkResult[];
  ai_explanation: string | null;
  alternatives: TrademarkAlternative[];
  warnings: string[];
  notice: string;
}

export interface TrademarkAlternative {
  name: string;
  reason: string;
  closest_match_similarity: number;
  best_match: string;
  closest_match_ml_classification: string;
}

// UI-facing summary derived from the real results array.
export interface TrademarkSummary {
  count: number;
  maxCombined: number;
  averageCombined: number;
  highRiskCount: number;
  mediumRiskCount: number;
  lowRiskCount: number;
  averageConfidence: number;
  maxConfidence: number;
}

export interface PatentResult {
  id: string;
  title: string;
  applicant: string;
  patentNumber: string;
  filingDate: string;
  status: string;
  abstract: string;
  similarity: number;
  ipcClass: string;
}

export interface IndustrialDesignResult {
  id: string;
  title: string;
  applicant: string;
  registrationNumber: string;
  filingDate: string;
  status: string;
  similarity: number;
  locarnoClass: string;
  imageDescription: string;
}

export type Page =
  | 'dashboard'
  | 'trademark'
  | 'patent'
  | 'design'
  | 'about';
