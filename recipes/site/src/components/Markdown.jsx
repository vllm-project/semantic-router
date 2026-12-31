import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Command, ShellCode } from "@/components/ui";

const SHELL = new Set(["bash", "sh", "shell", "zsh", "console"]);

const components = {
  table: ({ children }) => <div className="md-table" tabIndex={0}><table>{children}</table></div>,
  pre: ({ children }) => <pre className="md-pre" tabIndex={0}>{children}</pre>,
  code: ({ className, children, ...rest }) => {
    const lang = className?.match(/language-(\w+)/)?.[1];
    if (!lang || !SHELL.has(lang)) return <code className={className} {...rest}>{children}</code>;
    return <code className={className}><ShellCode>{children}</ShellCode></code>;
  },
};

// Use the same copyable shell blocks as the Engine's generated commands.
const commands = {
  ...components,
  pre: ({ children }) => {
    const { className, children: code } = children?.props || {};
    const lang = className?.match(/language-(\w+)/)?.[1];
    if (!SHELL.has(lang) || typeof code !== "string") return components.pre({ children });
    return <div className="mb-4"><Command code={code.trimEnd()} label="Copy command" dense /></div>;
  },
};

export function Markdown({ children, className = "md", copyCommands = false }) {
  return (
    <div className={className}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={copyCommands ? commands : components}>{children}</ReactMarkdown>
    </div>
  );
}
