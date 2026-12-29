package com.dw.rag;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.github.javaparser.JavaParser;
import com.github.javaparser.ParseResult;
import com.github.javaparser.ParserConfiguration;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.body.ClassOrInterfaceDeclaration;
import com.github.javaparser.ast.body.FieldDeclaration;
import com.github.javaparser.ast.body.MethodDeclaration;
import com.github.javaparser.ast.body.VariableDeclarator;
import com.github.javaparser.ast.expr.MethodCallExpr;
import com.github.javaparser.ast.expr.ObjectCreationExpr;
import com.github.javaparser.ast.expr.StringLiteralExpr;
import com.github.javaparser.ast.type.ClassOrInterfaceType;
import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.CombinedTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.JavaParserTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.ReflectionTypeSolver;
import org.yaml.snakeyaml.Yaml;

import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.*;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Java DataStream / Table API Flink AST & Lineage Parser powered by JavaParser.
 * Outputs unified Job Artifact JSON conforming to schemas/job_artifact.schema.json.
 */
public class FlinkAstParser {

    private static final Set<String> OPERATOR_METHODS = new HashSet<>(Arrays.asList(
            "addSource", "fromSource", "flatMap", "map", "filter", "keyBy",
            "process", "reduce", "aggregate", "connect", "union", "broadcast",
            "addSink", "sinkTo", "assignTimestampsAndWatermarks",
            "window", "countWindow", "timeWindow", "getSideOutput"
    ));

    private static final Set<String> WINDOW_METHODS = new HashSet<>(Arrays.asList(
            "window", "countWindow", "timeWindow", "windowAll"
    ));

    private static final Set<String> WATERMARK_HINTS = new HashSet<>(Arrays.asList(
            "assignTimestampsAndWatermarks", "WatermarkStrategy"
    ));

    private static final Set<String> TTL_HINTS = new HashSet<>(Arrays.asList(
            "StateTtlConfig", "enableTimeToLive"
    ));

    private static final Set<String> SIDEOUT_HINTS = new HashSet<>(Arrays.asList(
            "getSideOutput", "OutputTag"
    ));

    private static final Set<String> BROADCAST_HINTS = new HashSet<>(Arrays.asList(
            "broadcast", "MapStateDescriptor"
    ));

    static class ParsedClass {
        String simpleName;
        String fullName;
        String relPath;
        CompilationUnit cu;
        String rawCode;
    }

    public static void main(String[] args) throws Exception {
        Map<String, String> cli = parseArgs(args);
        String repoPathStr = cli.get("repo-path");
        String outputStr = cli.get("output");
        String configFileStr = cli.getOrDefault("config-file", "");
        String rulesFileStr = cli.getOrDefault("rules", "");
        String repoNameOverride = cli.getOrDefault("repo-name", "");

        if (repoPathStr == null || outputStr == null) {
            System.err.println("Usage: java -jar flink-ast-parser.jar --repo-path <dir> --output <json> [--config-file <props>] [--rules <yml>]");
            System.exit(1);
        }

        Path repoRoot = Paths.get(repoPathStr).toAbsolutePath().normalize();
        String repoName = repoNameOverride.isEmpty() ? repoRoot.getFileName().toString() : repoNameOverride;

        Map<String, Object> rules = loadRules(rulesFileStr);
        Properties nacosProps = loadAllProperties(repoRoot, configFileStr);

        // Configure JavaParser + SymbolSolver
        CombinedTypeSolver typeSolver = new CombinedTypeSolver();
        typeSolver.add(new ReflectionTypeSolver());
        Path mainJavaDir = repoRoot.resolve("src/main/java");
        if (Files.isDirectory(mainJavaDir)) {
            typeSolver.add(new JavaParserTypeSolver(mainJavaDir));
        }
        ParserConfiguration parserConfig = new ParserConfiguration()
                .setSymbolResolver(new JavaSymbolSolver(typeSolver))
                .setLanguageLevel(ParserConfiguration.LanguageLevel.JAVA_11);
        JavaParser javaParser = new JavaParser(parserConfig);

        // 1. Parse all .java files in repository
        List<ParsedClass> allClasses = new ArrayList<>();
        Map<String, ParsedClass> classBySimpleName = new HashMap<>();
        Map<String, String> constantValues = new HashMap<>();

        List<Path> javaFiles = findFiles(repoRoot, ".java");
        for (Path jf : javaFiles) {
            String raw = Files.readString(jf, StandardCharsets.UTF_8);
            ParseResult<CompilationUnit> result = javaParser.parse(raw);
            if (result.getResult().isEmpty()) {
                continue;
            }
            CompilationUnit cu = result.getResult().get();
            String relPath = repoRoot.relativize(jf).toString().replace('\\', '/');
            String pkg = cu.getPackageDeclaration().map(p -> p.getNameAsString()).orElse("");

            // Extract static final String constants for config key resolution
            for (ClassOrInterfaceDeclaration cid : cu.findAll(ClassOrInterfaceDeclaration.class)) {
                String cName = cid.getNameAsString();
                for (FieldDeclaration fd : cid.getFields()) {
                    for (VariableDeclarator vd : fd.getVariables()) {
                        vd.getInitializer().ifPresent(init -> {
                            if (init instanceof StringLiteralExpr) {
                                String val = ((StringLiteralExpr) init).asString();
                                constantValues.put(cName + "." + vd.getNameAsString(), val);
                                constantValues.put(vd.getNameAsString(), val);
                            }
                        });
                    }
                }
            }

            Optional<ClassOrInterfaceDeclaration> primary = cu.getTypes().stream()
                    .filter(t -> t instanceof ClassOrInterfaceDeclaration)
                    .map(t -> (ClassOrInterfaceDeclaration) t)
                    .findFirst();
            if (primary.isPresent()) {
                ParsedClass pc = new ParsedClass();
                pc.simpleName = primary.get().getNameAsString();
                pc.fullName = pkg.isEmpty() ? pc.simpleName : pkg + "." + pc.simpleName;
                pc.relPath = relPath;
                pc.cu = cu;
                pc.rawCode = raw;
                allClasses.add(pc);
                classBySimpleName.put(pc.simpleName, pc);
            }
        }

        // 2. Find Flink Entry classes (main() + StreamExecutionEnvironment / StreamTableEnvironment)
        List<ParsedClass> entryClasses = new ArrayList<>();
        for (ParsedClass pc : allClasses) {
            boolean hasMain = pc.cu.findAll(MethodDeclaration.class).stream()
                    .anyMatch(m -> m.getNameAsString().equals("main") && m.isStatic());
            boolean hasFlinkEnv = pc.rawCode.contains("StreamExecutionEnvironment")
                    || pc.rawCode.contains("StreamTableEnvironment");
            if (hasMain && hasFlinkEnv) {
                entryClasses.add(pc);
            }
        }

        List<Map<String, Object>> artifacts = new ArrayList<>();
        for (ParsedClass entry : entryClasses) {
            artifacts.add(buildJobArtifact(repoRoot, repoName, entry, allClasses, classBySimpleName, constantValues, nacosProps, rules));
        }

        Path outPath = Paths.get(outputStr);
        if (outPath.getParent() != null) {
            Files.createDirectories(outPath.getParent());
        }
        ObjectMapper mapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
        mapper.writeValue(outPath.toFile(), artifacts);
        System.out.printf("[flink-ast-parser] Repo=%s | JavaFiles=%d | Jobs=%d -> %s%n",
                repoName, javaFiles.size(), artifacts.size(), outPath);
    }

    private static Map<String, Object> buildJobArtifact(
            Path repoRoot,
            String repoName,
            ParsedClass entry,
            List<ParsedClass> allClasses,
            Map<String, ParsedClass> classBySimpleName,
            Map<String, String> constantValues,
            Properties nacosProps,
            Map<String, Object> rules
    ) throws IOException {
        boolean isTableApi = entry.rawCode.contains("StreamTableEnvironment");
        String jobType = isTableApi ? "flink_table_sql" : "flink_datastream";
        String jobId = repoName + "::" + entry.simpleName;

        // Collect operators, stream features, referenced operator classes, SQL templates
        List<Map<String, Object>> operators = new ArrayList<>();
        Set<String> windows = new LinkedHashSet<>();
        Set<String> watermarks = new LinkedHashSet<>();
        Set<String> stateTtls = new LinkedHashSet<>();
        Set<String> sideOutputs = new LinkedHashSet<>();
        Set<String> broadcastStates = new LinkedHashSet<>();
        Set<String> referencedClasses = new LinkedHashSet<>();
        Set<String> referencedSqlFiles = new LinkedHashSet<>();

        for (MethodCallExpr mc : entry.cu.findAll(MethodCallExpr.class)) {
            String mName = mc.getNameAsString();

            if (OPERATOR_METHODS.contains(mName)) {
                Map<String, Object> op = new LinkedHashMap<>();
                op.put("method", mName);
                op.put("line", mc.getBegin().map(p -> p.line).orElse(0));
                List<String> created = mc.getArguments().stream()
                        .flatMap(a -> a.findAll(ObjectCreationExpr.class).stream())
                        .map(oce -> oce.getType().getNameAsString())
                        .collect(Collectors.toList());
                if (!created.isEmpty()) {
                    op.put("operator_classes", created);
                    referencedClasses.addAll(created);
                }
                operators.add(op);
            }

            if (WINDOW_METHODS.contains(mName)) {
                windows.add(mName + "(" + mc.getArguments().stream().map(Object::toString).collect(Collectors.joining(", ")) + ")");
            }
            if (WATERMARK_HINTS.contains(mName) || mc.toString().contains("WatermarkStrategy")) {
                watermarks.add(truncate(mc.toString(), 120));
            }
            if (TTL_HINTS.contains(mName)) {
                stateTtls.add(truncate(mc.toString(), 120));
            }
            if (SIDEOUT_HINTS.contains(mName)) {
                sideOutputs.add(truncate(mc.toString(), 120));
            }
            if (BROADCAST_HINTS.contains(mName)) {
                broadcastStates.add(truncate(mc.toString(), 120));
            }
            if (mName.equals("loadSqlFile") && !mc.getArguments().isEmpty()) {
                mc.getArgument(0).ifStringLiteralExpr(s -> referencedSqlFiles.add(s.asString()));
            }
        }

        // Also scan all repo classes for StateTtlConfig / OutputTag / WatermarkStrategy inside operator classes
        for (ParsedClass pc : allClasses) {
            if (pc == entry) continue;
            if (pc.rawCode.contains("StateTtlConfig")) {
                stateTtls.add(pc.simpleName + " (uses StateTtlConfig)");
            }
            if (pc.rawCode.contains("WatermarkStrategy")) {
                watermarks.add(pc.simpleName + " (uses WatermarkStrategy)");
            }
            if (pc.rawCode.contains("OutputTag")) {
                sideOutputs.add(pc.simpleName + " (uses OutputTag)");
            }
        }

        // Extract Lineage (Sources & Sinks) from Nacos properties + YAML rules
        List<Map<String, Object>> sources = new ArrayList<>();
        List<Map<String, Object>> sinks = new ArrayList<>();
        extractLineageFromProperties(nacosProps, rules, sources, sinks);

        // Extract Checkpoint metadata from Nacos properties
        Map<String, Object> checkpoint = new LinkedHashMap<>();
        if (nacosProps.containsKey("flink.checkpoint.interval")) {
            checkpoint.put("interval_ms", nacosProps.getProperty("flink.checkpoint.interval"));
        }
        if (nacosProps.containsKey("flink.checkpoint.timeout")) {
            checkpoint.put("timeout_ms", nacosProps.getProperty("flink.checkpoint.timeout"));
        }
        if (nacosProps.containsKey("flink.checkpoint.dir")) {
            checkpoint.put("dir", nacosProps.getProperty("flink.checkpoint.dir"));
        }

        Map<String, Object> streamFeatures = new LinkedHashMap<>();
        streamFeatures.put("operators", operators);
        streamFeatures.put("windows", new ArrayList<>(windows));
        streamFeatures.put("watermarks", new ArrayList<>(watermarks));
        streamFeatures.put("state_ttls", new ArrayList<>(stateTtls));
        streamFeatures.put("side_outputs", new ArrayList<>(sideOutputs));
        streamFeatures.put("broadcast_states", new ArrayList<>(broadcastStates));
        streamFeatures.put("checkpoint", checkpoint);

        // Build Chunks: 1) Main Entry, 2) Referenced Operators, 3) Referenced POJOs/DTOs, 4) SQL templates
        List<Map<String, Object>> chunks = new ArrayList<>();
        chunks.add(makeJavaChunk(jobId, "flink_main", entry, new ArrayList<>(referencedClasses),
                "Flink 作业主入口类，定义 DataStream/Table 拓扑与 Source/Sink 链路"));

        Set<String> pojoCandidates = new LinkedHashSet<>();
        for (String clsName : referencedClasses) {
            ParsedClass opClass = classBySimpleName.get(clsName);
            if (opClass != null && opClass != entry) {
                List<String> calls = extractClassReferences(opClass, classBySimpleName);
                pojoCandidates.addAll(calls);
                chunks.add(makeJavaChunk(jobId, "flink_operator", opClass, calls,
                        "Flink 算子类 " + opClass.simpleName + "（由 " + entry.simpleName + " 调用）"));
            }
        }

        // Include referenced POJOs / DTOs / Enums / ConfigConst (1-Hop)
        for (String refName : pojoCandidates) {
            if (referencedClasses.contains(refName) || refName.equals(entry.simpleName)) {
                continue;
            }
            ParsedClass refClass = classBySimpleName.get(refName);
            if (refClass != null) {
                String cType = refClass.relPath.contains("/config/") || refClass.relPath.contains("/constants/")
                        ? "flink_config" : "flink_pojo";
                chunks.add(makeJavaChunk(jobId, cType, refClass, Collections.emptyList(),
                        "关联类/数据结构 " + refClass.simpleName));
            }
        }

        // Include resource SQL templates (e.g. src/main/resources/sql/*.sql)
        List<Path> resSqlFiles = findFiles(repoRoot.resolve("src/main/resources"), ".sql");
        for (Path sf : resSqlFiles) {
            String rel = repoRoot.relativize(sf).toString().replace('\\', '/');
            String sqlRaw = Files.readString(sf, StandardCharsets.UTF_8);
            Map<String, Object> chunk = new LinkedHashMap<>();
            chunk.put("chunk_id", jobId + "::sql_tpl::" + sf.getFileName().toString());
            chunk.put("chunk_type", "sql_template");
            chunk.put("file_path", rel);
            chunk.put("symbol", sf.getFileName().toString());
            chunk.put("start_line", 1);
            chunk.put("end_line", sqlRaw.split("\r?\n").length);
            chunk.put("calls", Collections.emptyList());
            chunk.put("business_summary", "Flink Table API SQL 模板 " + sf.getFileName());
            chunk.put("code_text", sqlRaw);
            chunk.put("metadata", Map.of("referenced_in_main", referencedSqlFiles.stream().anyMatch(rel::endsWith)));
            chunks.add(chunk);
        }

        Map<String, Object> lineage = new LinkedHashMap<>();
        lineage.put("sources", sources);
        lineage.put("sinks", sinks);
        lineage.put("internal_edges", Collections.emptyList());

        String summary = String.format(
                "Flink 作业 [%s] (%s)，入口 %s。数据源 %d 个，输出目标 %d 个，核心算子 %d 个，关键流控特征：Window(%d)/Watermark(%d)/StateTTL(%d)/SideOutput(%d)/Broadcast(%d)。",
                repoName, jobType, entry.simpleName, sources.size(), sinks.size(), operators.size(),
                windows.size(), watermarks.size(), stateTtls.size(), sideOutputs.size(), broadcastStates.size()
        );

        Map<String, Object> artifact = new LinkedHashMap<>();
        artifact.put("job_id", jobId);
        artifact.put("job_type", jobType);
        artifact.put("repo_name", repoName);
        artifact.put("entry_file", entry.relPath);
        artifact.put("commit_sha", "");
        artifact.put("dag_description", nacosProps.getProperty("flink.job.exec.name", repoName));
        artifact.put("business_summary", summary);
        artifact.put("lineage", lineage);
        artifact.put("stream_features", streamFeatures);
        artifact.put("chunks", chunks);
        artifact.put("metadata", Map.of(
                "main_class", entry.fullName,
                "consumer_group", nacosProps.getProperty("kafka.consumer.group.id", ""),
                "total_java_classes", allClasses.size(),
                "constants_indexed", constantValues.size()
        ));
        return artifact;
    }

    @SuppressWarnings("unchecked")
    private static void extractLineageFromProperties(
            Properties props,
            Map<String, Object> rules,
            List<Map<String, Object>> sources,
            List<Map<String, Object>> sinks
    ) {
        Map<String, Object> flinkRules = (Map<String, Object>) rules.getOrDefault("flink", Collections.emptyMap());
        Map<String, List<String>> keyPatterns = (Map<String, List<String>>) flinkRules.getOrDefault("nacos_key_patterns", Collections.emptyMap());

        List<Pattern> kafkaSrcPats = compilePatterns(keyPatterns.getOrDefault("kafka_source_keys", Collections.emptyList()));
        List<Pattern> kafkaSinkPats = compilePatterns(keyPatterns.getOrDefault("kafka_sink_keys", Collections.emptyList()));
        List<Pattern> holoSinkPats = compilePatterns(keyPatterns.getOrDefault("hologres_sink_keys", Collections.emptyList()));
        List<Pattern> pgCdcPats = compilePatterns(keyPatterns.getOrDefault("pg_cdc_table_keys", Collections.emptyList()));

        Set<String> seenSrc = new HashSet<>();
        Set<String> seenSink = new HashSet<>();

        for (String key : props.stringPropertyNames()) {
            String rawVal = props.getProperty(key, "").trim();
            if (rawVal.isEmpty() || rawVal.startsWith("${")) {
                continue;
            }
            if (matchesAny(key, kafkaSinkPats)) {
                addSplitAssets(sinks, seenSink, "kafka_topic", rawVal, key);
            } else if (matchesAny(key, kafkaSrcPats)) {
                addSplitAssets(sources, seenSrc, "kafka_topic", rawVal, key);
            } else if (matchesAny(key, holoSinkPats)) {
                addSplitAssets(sinks, seenSink, "table", rawVal.toLowerCase(), key);
            } else if (matchesAny(key, pgCdcPats)) {
                addSplitAssets(sources, seenSrc, "pg_cdc", rawVal.toLowerCase(), key);
            }
        }
    }

    private static void addSplitAssets(
            List<Map<String, Object>> list,
            Set<String> seen,
            String type,
            String rawVal,
            String configKey
    ) {
        for (String item : rawVal.split(",")) {
            String cleaned = item.trim();
            if (cleaned.isEmpty()) continue;
            String dedupKey = type + "::" + cleaned;
            if (seen.add(dedupKey)) {
                Map<String, Object> asset = new LinkedHashMap<>();
                asset.put("type", type);
                asset.put("name", cleaned);
                asset.put("confidence", "nacos_config");
                asset.put("config_key", configKey);
                list.add(asset);
            }
        }
    }

    private static Map<String, Object> makeJavaChunk(
            String jobId,
            String chunkType,
            ParsedClass pc,
            List<String> calls,
            String summary
    ) {
        int lineCount = pc.rawCode.split("\r?\n").length;
        Map<String, Object> chunk = new LinkedHashMap<>();
        chunk.put("chunk_id", jobId + "::" + pc.simpleName);
        chunk.put("chunk_type", chunkType);
        chunk.put("file_path", pc.relPath);
        chunk.put("symbol", pc.fullName);
        chunk.put("start_line", 1);
        chunk.put("end_line", lineCount);
        chunk.put("calls", calls);
        chunk.put("business_summary", summary);
        chunk.put("code_text", pc.rawCode);
        chunk.put("metadata", Map.of("simple_name", pc.simpleName));
        return chunk;
    }

    private static List<String> extractClassReferences(ParsedClass pc, Map<String, ParsedClass> knownClasses) {
        Set<String> refs = new LinkedHashSet<>();
        for (ClassOrInterfaceType t : pc.cu.findAll(ClassOrInterfaceType.class)) {
            String name = t.getNameAsString();
            if (knownClasses.containsKey(name) && !name.equals(pc.simpleName)) {
                refs.add(name);
            }
        }
        return new ArrayList<>(refs);
    }

    private static List<Pattern> compilePatterns(List<String> regexList) {
        return regexList.stream().map(Pattern::compile).collect(Collectors.toList());
    }

    private static boolean matchesAny(String key, List<Pattern> patterns) {
        for (Pattern p : patterns) {
            if (p.matcher(key).matches()) return true;
        }
        return false;
    }

    private static String truncate(String s, int maxLen) {
        String single = s.replaceAll("\\s+", " ").trim();
        return single.length() <= maxLen ? single : single.substring(0, maxLen) + "...";
    }

    private static List<Path> findFiles(Path root, String ext) throws IOException {
        if (!Files.exists(root)) return Collections.emptyList();
        try (Stream<Path> s = Files.walk(root)) {
            return s.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().endsWith(ext))
                    .sorted()
                    .collect(Collectors.toList());
        }
    }

    private static Properties loadAllProperties(Path repoRoot, String externalConfigFile) throws IOException {
        Properties props = new Properties();
        // 1) Local resources/*.properties
        for (Path pf : findFiles(repoRoot.resolve("src/main/resources"), ".properties")) {
            loadPropFile(pf, props);
        }
        // 2) External Nacos properties overrides local defaults
        if (externalConfigFile != null && !externalConfigFile.isEmpty()) {
            Path extPath = Paths.get(externalConfigFile);
            if (Files.isRegularFile(extPath)) {
                loadPropFile(extPath, props);
            }
        }
        return props;
    }

    private static void loadPropFile(Path path, Properties target) throws IOException {
        try (InputStream is = Files.newInputStream(path);
             InputStreamReader reader = new InputStreamReader(is, StandardCharsets.UTF_8)) {
            target.load(reader);
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> loadRules(String rulesFile) throws IOException {
        if (rulesFile == null || rulesFile.isEmpty()) return Collections.emptyMap();
        Path p = Paths.get(rulesFile);
        if (!Files.isRegularFile(p)) return Collections.emptyMap();
        Yaml yaml = new Yaml();
        try (InputStream is = Files.newInputStream(p)) {
            Object obj = yaml.load(is);
            return obj instanceof Map ? (Map<String, Object>) obj : Collections.emptyMap();
        }
    }

    private static Map<String, String> parseArgs(String[] args) {
        Map<String, String> map = new HashMap<>();
        for (int i = 0; i < args.length; i++) {
            if (args[i].startsWith("--") && i + 1 < args.length) {
                map.put(args[i].substring(2), args[i + 1]);
                i++;
            }
        }
        return map;
    }
}
