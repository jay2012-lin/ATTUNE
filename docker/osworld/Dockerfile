FROM happysixd/osworld-docker:latest
ARG NGINX_DEB=1.30.6-1~trixie
COPY nginx_signing.asc /usr/share/keyrings/nginx-archive-keyring.asc
RUN set -eux; \
    tar -C / -cpf /tmp/nginx.keep.tar etc/nginx var/log/nginx var/lib/nginx; \
    echo "deb [signed-by=/usr/share/keyrings/nginx-archive-keyring.asc] http://nginx.org/packages/debian trixie nginx" > /etc/apt/sources.list.d/nginx.list; \
    printf 'Package: nginx\nPin: origin nginx.org\nPin-Priority: 900\n' > /etc/apt/preferences.d/99nginx; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends -o Dpkg::Options::=--force-confold nginx=$NGINX_DEB; \
    apt-get purge -y nginx-common 2>/dev/null || true; \
    rm -rf /etc/nginx; tar -C / -xpf /tmp/nginx.keep.tar; rm /tmp/nginx.keep.tar; \
    rm -rf /var/lib/apt/lists/*; \
    dpkg -l | grep -i nginx; nginx -v; nginx -t
LABEL rsigui.sec=sec1 org.opencontainers.image.description="happysixd/osworld-docker, security-patched (nginx 1.30.6 from nginx.org)"
