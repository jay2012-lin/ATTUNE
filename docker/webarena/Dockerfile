ARG BASE=rsigui/webarena-verified-shopping:0.1.0-sec1

FROM alpine:3.16 AS builder
ARG PHP_VERSION=8.2.35
ARG NGINX_VERSION=1.30.6
ARG PY_VERSION=3.12.15
ARG JOBS=24
RUN printf 'http://dl-cdn.alpinelinux.org/alpine/v3.16/main\nhttp://dl-cdn.alpinelinux.org/alpine/v3.16/community\n' > /etc/apk/repositories \
 && apk add --no-cache autoconf dpkg-dev dpkg file g++ gcc libc-dev make pkgconf re2c bison linux-headers coreutils \
      tar xz scanelf binutils \
      argon2-dev curl-dev gnu-libiconv-dev libsodium-dev libxml2-dev oniguruma-dev openssl-dev readline-dev sqlite-dev zlib-dev \
      bzip2-dev freetype-dev libjpeg-turbo-dev libpng-dev gettext-dev gmp-dev imap-dev icu-dev openldap-dev cyrus-sasl-dev \
      libpq-dev aspell-dev tidyhtml-dev libxslt-dev libzip-dev \
      imagemagick-dev libmemcached-dev librdkafka-dev libssh2-dev yaml-dev util-linux-dev zstd-dev brotli-dev \
      pcre-dev libffi-dev xz-dev ncurses-dev
COPY src/ /src/
RUN cd /src && sha256sum -c SHA256SUMS

ENV PHP_CFLAGS="-fstack-protector-strong -fpic -fpie -O2 -D_LARGEFILE_SOURCE -D_FILE_OFFSET_BITS=64" \
    PHP_CPPFLAGS="-fstack-protector-strong -fpic -fpie -O2 -D_LARGEFILE_SOURCE -D_FILE_OFFSET_BITS=64" \
    PHP_LDFLAGS="-Wl,-O1 -pie"
RUN if [ -f /usr/include/gnu-libiconv/iconv.h ]; then cp /usr/include/gnu-libiconv/iconv.h /usr/include/iconv.h; fi \
 && mkdir -p /usr/src/php /usr/local/etc/php/conf.d && tar -xJf /src/php-$PHP_VERSION.tar.xz -C /usr/src/php --strip-components=1 \
 && cd /usr/src/php \
 && export CFLAGS="$PHP_CFLAGS" CPPFLAGS="$PHP_CPPFLAGS" LDFLAGS="$PHP_LDFLAGS" \
 && ./configure --build=x86_64-linux-musl --with-config-file-path=/usr/local/etc/php --with-config-file-scan-dir=/usr/local/etc/php/conf.d \
      --enable-option-checking=fatal --with-mhash --with-pic --enable-ftp --enable-mbstring --enable-mysqlnd --with-password-argon2 \
      --with-sodium=shared --with-pdo-sqlite=/usr --with-sqlite3=/usr --with-curl --with-iconv=/usr --with-openssl --with-readline \
      --with-zlib --disable-phpdbg --with-pear --disable-cgi --enable-fpm --with-fpm-user=www-data --with-fpm-group=www-data \
 && make -j$JOBS && make install && make clean \
 && php -r 'exit(ICONV_IMPL === "libiconv" ? 0 : 1);'

RUN set -e; cd /usr/src/php/ext; export CFLAGS="$PHP_CFLAGS" CPPFLAGS="$PHP_CPPFLAGS" LDFLAGS="$PHP_LDFLAGS"; \
    bx() { e=$1; shift; (cd $e && phpize >/dev/null && ./configure "$@" >/dev/null && make -j$JOBS >/dev/null && make install >/dev/null) \
           || { echo "ext $e failed"; exit 1; }; echo "built $e"; }; \
    bx bcmath; bx bz2; bx calendar; bx exif; bx gd --with-freetype --with-jpeg; bx gettext; bx gmp; \
    bx imap --with-imap --with-imap-ssl; bx intl; bx ldap --with-ldap --with-ldap-sasl; bx mysqli; bx pcntl; bx pdo_mysql; \
    bx pgsql; bx pdo_pgsql; bx pspell; bx shmop; bx soap; bx sockets; bx sysvshm; bx sysvmsg; bx sysvsem; bx tidy; bx xsl; bx zip

RUN set -e; mkdir -p /tmp/pecl; cd /tmp/pecl; export CFLAGS="$PHP_CFLAGS" CPPFLAGS="$PHP_CPPFLAGS" LDFLAGS="$PHP_LDFLAGS"; \
    for p in $(cat /src/pecl/LIST); do \
      case $p in grpc-*|phalcon-*|swoole-*|mongodb-*) continue;; esac; \
      tar -xzf /src/pecl/$p.tgz; d=$(ls -d */ | grep -i "^${p}/\?$" | head -1); [ -d $d/extension ] && d=$d/extension; \
      case $p in xlswriter-*) opt=--enable-reader;; *) opt=;; esac; \
      (cd $d && phpize >/dev/null && ./configure $opt >/dev/null && make -j$JOBS >/dev/null && make install >/dev/null) || { echo "pecl $p failed"; exit 1; }; \
      echo "built $p"; done; rm -rf /tmp/pecl
RUN set -e; export CFLAGS="$PHP_CFLAGS" CPPFLAGS="$PHP_CPPFLAGS" LDFLAGS="$PHP_LDFLAGS"; p=$(grep ^mongodb- /src/pecl/LIST); \
    cd /tmp && tar -xzf /src/pecl/$p.tgz && cd $p && phpize >/dev/null && ./configure >/dev/null && make -j$JOBS >/dev/null && make install && rm -rf /tmp/$p
RUN set -e; export CFLAGS="$PHP_CFLAGS" CPPFLAGS="$PHP_CPPFLAGS" LDFLAGS="$PHP_LDFLAGS"; p=$(grep ^swoole- /src/pecl/LIST); \
    cd /tmp && tar -xzf /src/pecl/$p.tgz && cd $p && phpize >/dev/null && ./configure >/dev/null && make -j$JOBS >/dev/null && make install && rm -rf /tmp/$p
RUN set -e; export CFLAGS="$PHP_CFLAGS" CPPFLAGS="$PHP_CPPFLAGS" LDFLAGS="$PHP_LDFLAGS"; p=$(grep ^phalcon- /src/pecl/LIST); \
    cd /tmp && tar -xzf /src/pecl/$p.tgz && cd $p && phpize >/dev/null && ./configure >/dev/null && make -j$JOBS >/dev/null && make install && rm -rf /tmp/$p
RUN set -e; p=$(grep ^grpc- /src/pecl/LIST); \
    cd /tmp && tar -xzf /src/pecl/$p.tgz && cd $p && phpize >/dev/null && ./configure >/dev/null && make -j$JOBS >/dev/null && make install && rm -rf /tmp/$p

RUN set -e; cd /tmp && tar -xzf /src/nginx-$NGINX_VERSION.tar.gz && cd nginx-$NGINX_VERSION \
 && ./configure --prefix=/var/lib/nginx --sbin-path=/usr/sbin/nginx --modules-path=/usr/lib/nginx/modules --conf-path=/etc/nginx/nginx.conf \
      --pid-path=/run/nginx/nginx.pid --lock-path=/run/nginx/nginx.lock --http-client-body-temp-path=/var/lib/nginx/tmp/client_body \
      --http-proxy-temp-path=/var/lib/nginx/tmp/proxy --http-fastcgi-temp-path=/var/lib/nginx/tmp/fastcgi \
      --http-uwsgi-temp-path=/var/lib/nginx/tmp/uwsgi --http-scgi-temp-path=/var/lib/nginx/tmp/scgi \
      --with-perl_modules_path=/usr/lib/perl5/vendor_perl --user=nginx --group=nginx --with-threads --with-file-aio --without-pcre2 \
      --with-http_ssl_module --with-http_v2_module --with-http_realip_module --with-http_addition_module --with-http_sub_module \
      --with-http_dav_module --with-http_flv_module --with-http_mp4_module --with-http_gunzip_module --with-http_gzip_static_module \
      --with-http_auth_request_module --with-http_random_index_module --with-http_secure_link_module --with-http_degradation_module \
      --with-http_slice_module --with-http_stub_status_module --with-mail=dynamic --with-mail_ssl_module --with-stream=dynamic \
      --with-stream_ssl_module --with-stream_realip_module --with-stream_ssl_preread_module \
      --with-cc-opt='-Os -fstack-clash-protection -Wformat -Werror=format-security' --with-ld-opt='-Wl,--as-needed,-O1,--sort-common' \
 && make -j$JOBS && mkdir -p /out/usr/sbin && install -m755 objs/nginx /out/usr/sbin/nginx && strip /out/usr/sbin/nginx && rm -rf /tmp/nginx-*

RUN set -e; cd /tmp && tar -xJf /src/Python-$PY_VERSION.tar.xz && cd Python-$PY_VERSION \
 && ./configure --prefix=/usr/local --build=x86_64-linux-musl --with-system-ffi --enable-loadable-sqlite-extensions --with-ensurepip=install \
 && make -j$JOBS && make install && cd / && rm -rf /tmp/Python-* \
 && /usr/local/bin/python3 -m pip install --no-cache-dir --disable-pip-version-check supervisor==4.3.0 \
 && rm -rf /usr/local/lib/python3.12/test /usr/local/lib/python3.12/idlelib /usr/local/lib/python3.12/tkinter /usr/local/lib/python3.12/turtledemo \
           /usr/local/lib/python3.12/config-3.12-*/libpython3.12.a /usr/local/bin/idle3* \
 && find /usr/local/lib/python3.12 -name __pycache__ -path '*/test*' -prune -exec rm -rf {} +

RUN set -e; rm -rf /usr/local/etc /usr/local/php/man; \
    find /usr/local -type f \( -perm -0111 -o -name '*.so' \) -exec sh -c 'file "$1" | grep -q ELF && strip --strip-unneeded "$1"' _ {} \; ; \
    mkdir -p /out/usr/local /out/usr/src && cp -a /usr/local/. /out/usr/local/; \
    cp /src/php-$PHP_VERSION.tar.xz /out/usr/src/php.tar.xz; cp /src/php-$PHP_VERSION.tar.xz.asc /out/usr/src/php.tar.xz.asc; \
    scanelf --needed --nobanner --format '%n#p' --recursive /out | tr ',' '\n' | sort -u | grep -v '^$' \
      | awk 'system("[ -e /out/usr/local/lib/" $1 " ]") == 0 { next } { print "so:" $1 }' > /out/rundeps; \
    cat /out/rundeps | tr '\n' ' '; echo; du -sh /out

FROM ${BASE}
ARG PHP_VERSION=8.2.35
ARG PHP_SHA256=5737b98601fe5ab1b8c5db0c82ed3158acb9283ed3081ffe2faffb9ac81455e6
RUN --mount=type=bind,from=builder,source=/out,target=/sec1 set -eux; \
    sed -i 's#https://dl-cdn.alpinelinux.org#http://dl-cdn.alpinelinux.org#' /etc/apk/repositories; \
    tar -C / -cpf /tmp/keep.tar etc/nginx etc/supervisord.conf etc/supervisor.d var/lib/nginx var/log/nginx run/nginx usr/share/nginx \
        etc/logrotate.d/nginx etc/logrotate.d/supervisord; \
    apk update -q || true; \
    apk del -q nginx supervisor python3 py3-appdirs py3-more-itertools py3-ordered-set py3-parsing py3-six py3-packaging py3-setuptools || true; \
    for p in nginx supervisor python3; do ! apk info -e $p >/dev/null; done; \
    rm -rf /usr/lib/python3.10 /usr/include/python3.10 /usr/lib/libpython3.10.so* /usr/lib/libpython3.so; \
    rm -rf /usr/local/lib/php /usr/local/include/php /usr/local/php /usr/local/sbin/php-fpm \
           /usr/local/bin/php /usr/local/bin/php-config /usr/local/bin/phpize /usr/local/bin/phar /usr/local/bin/phar.phar \
           /usr/local/bin/pear /usr/local/bin/peardev /usr/local/bin/pecl; \
    cp -a /sec1/usr/local/. /usr/local/; cp /sec1/usr/src/php.tar.xz* /usr/src/; install -m755 /sec1/usr/sbin/nginx /usr/sbin/nginx; \
    apk add -q --no-cache --upgrade $(cat /sec1/rundeps) || true; \
    tar -C / -xpf /tmp/keep.tar; rm /tmp/keep.tar; \
    ln -sf /usr/local/bin/python3 /usr/bin/python3; \
    for b in supervisord supervisorctl echo_supervisord_conf pidproxy; do ln -sf /usr/local/bin/$b /usr/bin/$b; done; \
    mkdir -p /run/nginx /var/lib/nginx/tmp; rm -rf /var/cache/apk/*; \
    for f in /usr/sbin/nginx /usr/local/bin/php /usr/local/sbin/php-fpm /usr/local/bin/python3; do \
      if ldd "$f" 2>&1 | grep -q 'not found\|Error'; then ldd "$f"; exit 1; fi; done; \
    for f in /usr/local/lib/php/extensions/*/*.so /usr/local/lib/python3.12/lib-dynload/*.so; do \
      if ldd "$f" 2>&1 | grep -q 'Error loading shared library'; then ldd "$f" 2>&1 | grep 'Error loading'; exit 1; fi; done; \
    php -v; php -m >/dev/null; php -n -r 'exit(0);'; [ -z "$(php -r '' 2>&1)" ]; php-fpm -t; nginx -v; \
    cp -a /etc/nginx /tmp/nginx.orig; grep -rl "listen \[::\]" /etc/nginx/ | xargs -r sed -i "/listen \[::\]/d"; nginx -t; \
    rm -rf /etc/nginx; mv /tmp/nginx.orig /etc/nginx; \
    python3 --version; supervisord --version; env-ctrl --help >/dev/null
ENV PHP_VERSION=${PHP_VERSION} \
    PHP_URL=https://www.php.net/distributions/php-${PHP_VERSION}.tar.xz \
    PHP_ASC_URL=https://www.php.net/distributions/php-${PHP_VERSION}.tar.xz.asc \
    PHP_SHA256=${PHP_SHA256} \
    GPG_KEYS="39B641343D8C104B2B146DC3F9C39DC0B9698544 E60913E4DF209907D8E30D96659A97C9CF2A795A 1198C0117593497A5EC5C199286AF1F9897469DC" \
    SWOOLE_VERSION=4.8.13
LABEL org.opencontainers.image.description="am1n3e WebArena-Verified site image, security-patched (PHP ${PHP_VERSION}, nginx 1.30.6, Python 3.12.15)" \
      rsigui.sec=sec2
