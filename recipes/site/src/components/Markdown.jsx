import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ShellCode } from "@/components/ui";

const SHELL = new Set(["bash", "sh", "shell", "zsh", "console"]);

const components = {
  table: ({ children }) => <div className="md-table"><table>{children}</table></div>,
  code: ({ className, children, ...rest }) => {
    const lang = className?.match(/language-(\w+)/)?.[1];
    if (!lang || !SHELL.has(lang)) return <code className={className} {...rest}>{children}</code>;
    return <code className={className}><ShellCode>{children}</ShellCode></code>;
  },
};

export function Markdown({ children, className = "md" }) {
  return (
    <div className={className}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{children}</ReactMarkdown>
    </div>
  );
}
