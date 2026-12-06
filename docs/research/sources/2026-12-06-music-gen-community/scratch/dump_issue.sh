#!/bin/bash
# usage: dump_issue.sh owner/repo number -> gh/issue_<repo>_<n>.json (issue + comments) and scratch/issue_<repo>_<n>.txt
r=$1; n=$2; base=$(echo $r|tr / _)_$n
gh api repos/$r/issues/$n > gh/issue_$base.json
gh api "repos/$r/issues/$n/comments?per_page=100" > gh/issue_${base}_comments.json
{ jq -r '"# \(.title)\n\(.user.login) \(.created_at[:10]) state=\(.state) comments=\(.comments) reactions=\(.reactions.total_count) \(.html_url)\n\(.body)"' gh/issue_$base.json
  jq -r '.[]|"\n--- \(.user.login) \(.created_at[:10]) r=\(.reactions.total_count)\n\(.body)"' gh/issue_${base}_comments.json; } > scratch/issue_$base.txt
