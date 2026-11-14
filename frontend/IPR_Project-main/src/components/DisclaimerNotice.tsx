import { ShieldAlert } from 'lucide-react';

export function DisclaimerNotice() {
  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 flex items-start gap-3">
      <ShieldAlert className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
      <p className="text-sm leading-relaxed text-amber-900">
        Experimental decision-support tool. Results are not legal advice and
        require verification against official IP registries.
      </p>
    </div>
  );
}
