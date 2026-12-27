# SPA 的登录页在验证前只需要入口包、登录组件和它们的依赖。
# 用户与后台组件分别校验 Cookie 和管理员身份，旧的哈希文件也使用相同规则。
location ~ ^/(?:docs|redoc|openapi\.json)(?:/|$) { return 404; }
location ~* ^/assets/.*\.(?:map|ts|vue|bak|sql|env|log|gz|zip)$ { return 404; }
location ~ ^/assets/p-[A-Za-z0-9_-]+\.(?:js|css)$ {
    try_files $uri =404;
}
location ~ ^/assets/r-[A-Za-z0-9_-]+\.(?:js|css)$ {
    auth_request /api/auth/me;
    try_files $uri =404;
}
# 后台、旧版未分级资源和未知资产均须管理员权限。
location /assets/ {
    auth_request /api/auth/admin-check;
    try_files $uri =404;
}
