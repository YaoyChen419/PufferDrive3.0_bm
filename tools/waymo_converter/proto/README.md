# Waymo Scenario 描述符

scenario.pb 是由 Waymo Open Dataset 官方 Scenario 定义生成的 FileDescriptorSet，含全部传递导入。源文件采用同目录的 Apache-2.0 许可证。转换时只需要 protobuf Python 运行库。

源版本见 [Waymo Open Dataset 99a4cb3](https://github.com/waymo-research/waymo-open-dataset/tree/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src)。更新时检出指定版本，从本仓库根目录执行：

~~~bash
uvx --from grpcio-tools python -m grpc_tools.protoc \
    -I "$WAYMO_SOURCE/src" --include_imports \
    --descriptor_set_out=tools/waymo_converter/proto/scenario.pb \
    waymo_open_dataset/protos/scenario.proto
~~~

同时更新 tools/waymo_converter/source.py 中的 PROTO_REVISION。
