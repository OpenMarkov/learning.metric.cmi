package org.openmarkov.learning.metric.util;

import org.openmarkov.core.model.network.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;

import java.util.List;
import java.util.stream.Collectors;

public class MetricUtils {

    private ProbNet probNet;
    private String classVariable;

    public MetricUtils(ProbNet probNet, String name){
        this.probNet=probNet;
        this.classVariable=name;

    }

    public List<Variable> getNonRootVariables(){
        return getNonRootNodes().stream().map(Node::getVariable).collect(Collectors.toList());
    }

    public List<Node> getNonRootNodes(){
        return probNet.getNodes().stream()
                .filter(n-> !n.getName().equalsIgnoreCase(classVariable))
                .collect(Collectors.toList());
    }

    public Node getRootNode(){
        return probNet.getNodes().stream().filter(n-> n.getName().equalsIgnoreCase(classVariable)).findFirst().get();
    }

    public static double sumArray(double[] freq, int b, int e, int rate){
        double result = 0;
        for(;b<e; ){
            result+= freq[b];
            b+=rate;
        }
        return result;
    }


}
