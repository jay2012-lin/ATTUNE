FROM huggingface/android_world@sha256:79f6ebec790e70be25ce2d041dca05dcaa9cde1c21d3cf64228db985435fd9f6
RUN rm -rf /android_world /server /scripts /docker_setup /apps
COPY android_world/ /aw_src/
RUN cd /aw_src && cp -r server scripts docker_setup apps / && chmod a+x /docker_setup/*.sh \
    && uv pip install --system --reinstall-package android_world /aw_src
WORKDIR /
ENTRYPOINT [ "./docker_setup/entrypoint.sh" ]
