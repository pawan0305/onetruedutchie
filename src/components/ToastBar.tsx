import { memo } from "react";
import { CloseIcon, UndoIcon } from "./Icons";

export interface ToastAction {
  label: string;
  onClick: () => void;
  primary?: boolean;
  undo?: boolean;
}

interface ToastBarProps {
  message: string;
  tone?: "default" | "warn" | "error" | "success";
  action?: ToastAction;
  onDismiss?: () => void;
}

export const ToastBar = memo(function ToastBar({
  message,
  tone = "default",
  action,
  onDismiss,
}: ToastBarProps) {
  return (
    <div className={`toast-pill tone-${tone}`} role="status" aria-live="polite">
      <span className="toast-text">{message}</span>
      {action && (
        <button
          type="button"
          className={`toast-action${action.primary ? " primary" : ""}`}
          onClick={action.onClick}
        >
          {action.undo && <UndoIcon size={12} />}
          <span>{action.label}</span>
        </button>
      )}
      {onDismiss && (
        <button
          type="button"
          className="toast-dismiss"
          onClick={onDismiss}
          aria-label="Dismiss"
        >
          <CloseIcon size={12} />
        </button>
      )}
    </div>
  );
});
