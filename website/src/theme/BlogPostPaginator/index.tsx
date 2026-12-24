import React from 'react'
import BlogPostPaginator from '@theme-original/BlogPostPaginator'
import type BlogPostPaginatorType from '@theme/BlogPostPaginator'
import type { WrapperProps } from '@docusaurus/types'
import { useBlogPost } from '@docusaurus/plugin-content-blog/client'

type Props = WrapperProps<typeof BlogPostPaginatorType>

/* A launch post (front matter `layout: launch`) ends on its own closing row, with no previous and next links. */
export default function BlogPostPaginatorWrapper(props: Props): React.ReactNode {
  const { frontMatter } = useBlogPost()

  if ((frontMatter as { layout?: string }).layout === 'launch') {
    return null
  }
  return <BlogPostPaginator {...props} />
}
