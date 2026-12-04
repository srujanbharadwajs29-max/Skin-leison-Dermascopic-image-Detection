import { ShieldAlert } from 'lucide-react';

interface DisclaimerBannerProps {
  compact?: boolean;
  title?: string;
}

export function DisclaimerBanner({
  compact = false,
  title = 'Academic Research & Screening-Support Notice',
}: DisclaimerBannerProps) {
  return (
    <aside
      aria-label="Medical safety disclaimer"
      className={`rounded-lg border border-slate-200 bg-slate-50 text-slate-700 ${
        compact ? 'px-4 py-3 text-xs' : 'px-5 py-4 text-sm'
      }`}
    >
      <div className="flex items-start gap-3">
        <ShieldAlert
          className="mt-0.5 h-4 w-4 shrink-0 text-[#0E7490]"
          aria-hidden="true"
        />
        <div className="space-y-1">
          <p className="font-semibold text-slate-900">{title}</p>
          <p className="leading-relaxed text-slate-600">
            This platform is an academic research prototype developed at Maharaja Institute of
            Technology Mysore. It is not a clinically approved medical diagnostic device, does not
            provide definitive diagnoses or treatment recommendations, and must not replace
            evaluation by a qualified dermatologist. Calibrated model confidence reflects validation
            statistics rather than individual clinical risk, and Grad-CAM maps indicate regions
            influencing model logits without proving medical correctness.
          </p>
        </div>
      </div>
    </aside>
  );
}
