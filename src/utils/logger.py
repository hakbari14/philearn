import os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class logger:

    def __init__(self, filename, compression_level=9, buffer_size=1024, column_types: dict[str, pa.DataType] | None = None):
        self.filename = filename
        self.writer = None
        self.schema = None

        self.compression_level = compression_level
        self.buffer_size = buffer_size
        self.column_types = column_types or {}

        self.buffer = []
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

    def append(self, records):
        if not records:
            return

        self.buffer.extend(records)
        while len(self.buffer) >= self.buffer_size:
            batch = self.buffer[:self.buffer_size]
            self.write_records(batch)
            del self.buffer[:self.buffer_size]


    def write_records(self, records):
        if not records:
            return

        df = pd.DataFrame(records)
        if self.schema is None:
            schema = pa.Schema.from_pandas(df, preserve_index=False)
            for column, data_type in self.column_types.items():
                index = schema.get_field_index(column)
                if index >= 0:
                    schema = schema.set(index, pa.field(column, data_type))

            self.schema = schema

        table = pa.Table.from_pandas(df, schema=self.schema, preserve_index=False)

        if self.writer is None:
            dictionary_columns = [
                column.name
                for column in self.schema
                if (
                    pa.types.is_string(column.type)
                    or pa.types.is_integer(column.type)
                )
            ]

            self.writer = pq.ParquetWriter(
                self.filename,
                self.schema,
                compression="zstd",
                compression_level=self.compression_level,
                use_dictionary=dictionary_columns,
                use_byte_stream_split=False,
                write_statistics=False
            )

        self.writer.write_table(table, row_group_size=self.buffer_size)
    
    def flush(self):
        if self.buffer:
            self.write_records(self.buffer)
            self.buffer.clear()

    def close(self):
        self.flush()
        if self.writer is not None:
            self.writer.close()
            self.writer = None