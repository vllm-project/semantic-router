import React from 'react'
import clsx from 'clsx'
import Link from '@docusaurus/Link'
import useBaseUrl from '@docusaurus/useBaseUrl'
import { useBlogPost } from '@docusaurus/plugin-content-blog/client'
import BlogPostItemContainer from '@theme/BlogPostItem/Container'
import BlogPostItemHeader from '@theme/BlogPostItem/Header'
import BlogPostItemContent from '@theme/BlogPostItem/Content'
import BlogPostItemFooter from '@theme/BlogPostItem/Footer'
import type { Props } from '@theme/BlogPostItem'

function formatDate(date: string): string {
  return new Intl.DateTimeFormat('en-US', {
    day: 'numeric',
    month: 'long',
    timeZone: 'UTC',
    year: 'numeric',
  }).format(new Date(date))
}

/* `icon` is a logo shown before the label. */
type LaunchAction = { label: string, href: string, primary?: boolean, icon?: string }

function LaunchButton({ action }: { action: LaunchAction }): React.ReactNode {
  const icon = useBaseUrl(action.icon ?? '')
  return (
    <Link
      className={clsx('site-launch__btn', action.primary && 'site-launch__btn--primary')}
      to={action.href}
    >
      {action.icon && (
        <img className="site-launch__btn-icon" src={icon} alt="" aria-hidden="true" height={18} />
      )}
      {action.label}
    </Link>
  )
}

type LaunchFrontMatter = {
  layout?: string
  dek?: string
  launch_actions?: LaunchAction[]
}

/* A name with a hyphen, such as MOBIUS-1, stays in one piece in a title: on a phone it would break there. */
function whole(title: string): React.ReactNode {
  return title.split(/(\S*-\S*)/).map((part, index) => (
    index % 2 ? <span className="launch-nowrap" key={`${index}-${part}`}>{part}</span> : part
  ))
}

/* The launch layout, for model-release posts (front matter `layout: launch`, with `hide_table_of_contents`): one
 * centred composition, the actions under the title, and the byline as a quiet line at the end. */
function LaunchPost({ children, className }: Props): React.ReactNode {
  const { metadata, frontMatter } = useBlogPost()
  const { authors, date, tags, title } = metadata
  const { dek, launch_actions: actions = [] } = frontMatter as LaunchFrontMatter
  const namedAuthors = authors.filter(author => Boolean(author.name))
  const colon = title.indexOf(': ')

  return (
    <BlogPostItemContainer className={clsx(className, 'site-launch')}>
      <header className="site-launch__header">
        <p className="site-launch__eyebrow">
          {'Release · '}
          <time dateTime={date}>{formatDate(date)}</time>
        </p>
        <h1>
          {colon > 0
            ? (
                <>
                  <span className="site-launch__title-line">{whole(title.slice(0, colon + 1))}</span>
                  {' '}
                  <span className="site-launch__title-line">{whole(title.slice(colon + 2))}</span>
                </>
              )
            : title}
        </h1>
        {dek && <p className="site-launch__dek">{dek}</p>}
        {actions.length > 0 && (
          <div className="site-launch__actions">
            {actions.map(action => <LaunchButton action={action} key={action.href} />)}
          </div>
        )}
      </header>
      <BlogPostItemContent className="site-blog-post__content site-launch__content">
        {children}
      </BlogPostItemContent>
      <footer className="site-launch__end">
        {namedAuthors.length > 0 && (
          <span>
            {'By '}
            {namedAuthors.map((author, index) => (
              <React.Fragment key={author.key ?? author.name ?? index}>
                {index > 0 && ', '}
                {author.url ? <Link to={author.url}>{author.name}</Link> : author.name}
              </React.Fragment>
            ))}
          </span>
        )}
        <time dateTime={date}>{formatDate(date)}</time>
        {tags.length > 0 && (
          <ul aria-label="Tags" className="site-launch__tags">
            {tags.map(tag => (
              <li key={tag.permalink}>
                <Link to={tag.permalink}>{`#${tag.label}`}</Link>
              </li>
            ))}
          </ul>
        )}
      </footer>
    </BlogPostItemContainer>
  )
}

export default function BlogPostItem({
  children,
  className,
}: Props): React.ReactNode {
  const { isBlogPostPage, metadata, frontMatter } = useBlogPost()

  if (isBlogPostPage && (frontMatter as LaunchFrontMatter).layout === 'launch') {
    return <LaunchPost className={className}>{children}</LaunchPost>
  }

  if (!isBlogPostPage) {
    return (
      <BlogPostItemContainer className={className}>
        <BlogPostItemHeader />
        <BlogPostItemContent>{children}</BlogPostItemContent>
        <BlogPostItemFooter />
      </BlogPostItemContainer>
    )
  }

  const {
    authors,
    date,
    readingTime,
    tags,
    title,
  } = metadata
  const namedAuthors = authors.filter(author => Boolean(author.name))

  return (
    <BlogPostItemContainer className={className}>
      <header className="site-blog-post__header">
        <Link className="site-blog-post__breadcrumb" to="/blog">
          Blog
        </Link>
        <h1>{title}</h1>
        <div className="site-blog-post__meta">
          <time dateTime={date}>{formatDate(date)}</time>
          {typeof readingTime !== 'undefined' && (
            <span>{`${Math.ceil(readingTime)} min read`}</span>
          )}
        </div>
        {namedAuthors.length > 0 && (
          <ul aria-label="Authors" className="site-blog-post__authors">
            {namedAuthors.map((author, index) => (
              <li className="site-blog-post__author" key={author.key ?? author.name ?? index}>
                {author.imageURL && (
                  <img
                    alt=""
                    className="site-blog-post__author-avatar"
                    loading="lazy"
                    src={author.imageURL}
                  />
                )}
                <div className="site-blog-post__author-details">
                  {author.url
                    ? (
                        <Link to={author.url}>{author.name}</Link>
                      )
                    : (
                        <span>{author.name}</span>
                      )}
                  {author.title && <small>{author.title}</small>}
                </div>
              </li>
            ))}
          </ul>
        )}
        {tags.length > 0 && (
          <ul aria-label="Tags" className="site-blog-post__tags">
            {tags.map(tag => (
              <li key={tag.permalink}>
                <Link to={tag.permalink}>{`#${tag.label}`}</Link>
              </li>
            ))}
          </ul>
        )}
      </header>
      <BlogPostItemContent className="site-blog-post__content">
        {children}
      </BlogPostItemContent>
    </BlogPostItemContainer>
  )
}
